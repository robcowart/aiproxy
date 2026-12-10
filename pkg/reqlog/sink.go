// Package reqlog writes every client request and response to Elasticsearch or OpenSearch, and reads them back.
//
// Each exchange is one main document in the <index> data stream. Values that would make it larger than
// main_document_bytes, and base64 media, are moved to chunk documents in <index>-chunks. A manifest in the main
// document records every move, so Reader.Get rebuilds the exact request and response.
package reqlog

import (
	"context"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/metrics"
	"go.uber.org/zap"
)

const (
	// maxItemAttempts bounds how often a document rejected with 429 or 5xx is sent again.
	maxItemAttempts = 5
	maxBackoff      = time.Minute
	warnInterval    = 30 * time.Second
)

// Sink queues entries and writes them in bulk requests. Log never blocks; when the queue is full the entry is
// dropped and counted.
type Sink struct {
	log    *zap.Logger
	m      *metrics.Metrics
	st     store
	reader *Reader
	setup  func(ctx context.Context) error

	limits        Limits
	media         MediaMode
	bodies        bool
	routes        map[string]bool
	index         string
	chunksIndex   string
	flushBytes    int
	flushInterval time.Duration
	maxQueue      int64

	ctx    context.Context
	cancel context.CancelFunc
	wake   chan struct{}
	done   chan struct{}

	mu       sync.Mutex
	queue    []*Entry
	queued   int64
	closed   bool
	flushNow bool

	warnMu   sync.Mutex
	lastWarn map[string]time.Time
}

// New builds a Sink from cfg. It renders the index templates and policy, so a bad custom template file fails here,
// but it does not contact the cluster; Start does that in the background.
func New(ctx context.Context, cfg config.RequestLogConfig, log *zap.Logger, m *metrics.Metrics) (*Sink, error) {
	st, err := newStore(ctx, cfg, false)
	if err != nil {
		return nil, err
	}
	var rst store = st
	if cfg.Reader.Username != "" || cfg.Reader.APIKey != "" {
		if rst, err = newStore(ctx, cfg, true); err != nil {
			return nil, err
		}
	}
	engine := Engine(cfg.Output)
	data := templateData{
		Index:         cfg.Index,
		ChunksIndex:   chunksIndexName(cfg.Index),
		Elasticsearch: engine == EngineElasticsearch,
		RetentionDays: cfg.Policy.RetentionDays,
		Version:       templateVersion,
	}
	if cfg.Policy.IsEnabled() {
		data.Policy = cfg.Policy.Name
	}
	reqTmpl, err := renderTemplate("requests.json", cfg.Template.File, data)
	if err != nil {
		return nil, err
	}
	chunkTmpl, err := renderTemplate("chunks.json", cfg.Template.ChunksFile, data)
	if err != nil {
		return nil, err
	}
	var policy []byte
	if cfg.Policy.IsEnabled() {
		name := "ilm_policy.json"
		if engine == EngineOpenSearch {
			name = "ism_policy.json"
		}
		if policy, err = renderTemplate(name, cfg.Policy.File, data); err != nil {
			return nil, err
		}
	}
	tmplMode, policyMode := Overwrite(cfg.Template.Overwrite), Overwrite(cfg.Policy.Overwrite)
	setup := func(ctx context.Context) error {
		if err := st.Ping(ctx); err != nil {
			return fmt.Errorf("ping: %w", err)
		}
		if policy != nil {
			if err := st.EnsurePolicy(ctx, cfg.Policy.Name, policy, policyMode); err != nil {
				return err
			}
		}
		if err := st.EnsureTemplate(ctx, cfg.Index, reqTmpl, tmplMode); err != nil {
			return err
		}
		return st.EnsureTemplate(ctx, data.ChunksIndex, chunkTmpl, tmplMode)
	}
	return newSink(st, rst, setup, cfg, log, m), nil
}

func chunksIndexName(index string) string { return index + "-chunks" }

func newSink(st, rst store, setup func(context.Context) error, cfg config.RequestLogConfig, log *zap.Logger, m *metrics.Metrics) *Sink {
	if log == nil {
		log = zap.NewNop()
	}
	routes := map[string]bool{}
	for _, r := range cfg.Routes {
		routes[r] = true
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &Sink{
		log:           log,
		m:             m,
		st:            st,
		reader:        &Reader{st: rst, index: cfg.Index, chunksIndex: chunksIndexName(cfg.Index)},
		setup:         setup,
		limits:        Limits{MainBytes: cfg.MainDocumentBytes, TextChunkBytes: cfg.TextChunkBytes, RawChunkBytes: cfg.RawChunkBytes},
		media:         MediaMode(cfg.Media),
		bodies:        cfg.Bodies != "metadata",
		routes:        routes,
		index:         cfg.Index,
		chunksIndex:   chunksIndexName(cfg.Index),
		flushBytes:    cfg.Bulk.FlushBytes,
		flushInterval: cfg.Bulk.FlushIntervalDuration(),
		maxQueue:      int64(cfg.QueueBytes),
		ctx:           ctx,
		cancel:        cancel,
		wake:          make(chan struct{}, 1),
		done:          make(chan struct{}),
		lastWarn:      map[string]time.Time{},
	}
}

// Reader returns a reader for the documents this sink writes.
func (s *Sink) Reader() *Reader { return s.reader }

// Wants reports whether requests to route are logged.
func (s *Sink) Wants(route string) bool { return s.routes[route] }

// Bodies reports whether request and response bodies should be captured.
func (s *Sink) Bodies() bool { return s.bodies }

// Start connects to the cluster, installs the templates and policy, and writes queued entries, all in the
// background. Connection failures are retried with backoff; entries wait in the queue meanwhile.
func (s *Sink) Start() { go s.run() }

// Log queues e. It does not block.
func (s *Sink) Log(e *Entry) {
	size := e.size()
	s.mu.Lock()
	if s.closed || s.queued+size > s.maxQueue {
		closed := s.closed
		s.mu.Unlock()
		s.count("dropped")
		if !closed {
			s.warn("queue_full", "request log queue full, entry dropped", zap.String("request_id", e.RequestID))
		}
		return
	}
	s.queue = append(s.queue, e)
	s.queued += size
	s.setQueueGauge()
	full := s.queued >= int64(s.flushBytes)
	s.mu.Unlock()
	s.count("queued")
	if full {
		s.signal()
	}
}

// Close writes what is queued and stops. When ctx ends first, the rest is dropped.
func (s *Sink) Close(ctx context.Context) error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.signal()
	select {
	case <-s.done:
		return nil
	case <-ctx.Done():
		s.cancel()
		<-s.done
		return ctx.Err()
	}
}

func (s *Sink) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *Sink) run() {
	defer close(s.done)
	defer s.cancel()
	ticker := time.NewTicker(s.flushInterval)
	defer ticker.Stop()
	connected := false
	backoff := time.Second
	for {
		if !connected {
			if err := s.setup(s.ctx); err != nil {
				s.setConnected(false)
				s.warn("connect", "request log cluster not ready, retrying", zap.Error(err), zap.Duration("retry_in", backoff))
				if s.isClosed() || !s.sleep(backoff) {
					s.dropQueue()
					return
				}
				backoff = min(backoff*2, maxBackoff)
				continue
			}
			connected = true
			backoff = time.Second
			s.setConnected(true)
			s.log.Info("request log connected", zap.String("index", s.index))
		}

		s.mu.Lock()
		var batch []*Entry
		if s.queued >= int64(s.flushBytes) || s.flushNow || s.closed {
			batch = s.popLocked()
		}
		if len(s.queue) == 0 {
			s.flushNow = false
		}
		closing := s.closed
		s.mu.Unlock()

		if len(batch) > 0 {
			s.send(batch)
			continue
		}
		if closing {
			return
		}
		select {
		case <-s.wake:
		case <-ticker.C:
			s.mu.Lock()
			s.flushNow = len(s.queue) > 0
			s.mu.Unlock()
		case <-s.ctx.Done():
			s.dropQueue()
			return
		}
	}
}

// popLocked takes entries from the front of the queue up to flushBytes, at least one.
func (s *Sink) popLocked() []*Entry {
	var n int
	var size int64
	for n < len(s.queue) && (n == 0 || size+s.queue[n].size() <= int64(s.flushBytes)) {
		size += s.queue[n].size()
		n++
	}
	batch := s.queue[:n:n]
	s.queue = s.queue[n:]
	s.queued -= size
	s.setQueueGauge()
	return batch
}

func (s *Sink) dropQueue() {
	s.mu.Lock()
	n := len(s.queue)
	s.queue, s.queued = nil, 0
	s.setQueueGauge()
	s.mu.Unlock()
	if n > 0 {
		s.log.Warn("request log entries dropped at shutdown", zap.Int("entries", n))
		for range n {
			s.count("dropped")
		}
	}
}

func (s *Sink) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

// sleep waits for d. It returns false when the sink is stopped.
func (s *Sink) sleep(d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-s.ctx.Done():
		return false
	}
}

// pendingDoc is one document to write and the entry it belongs to.
type pendingDoc struct {
	op    bulkOp
	entry *Entry
	main  bool
	safe  bool
}

// prepare builds and splits the documents of e: chunks first, then the main document.
func (s *Sink) prepare(e *Entry, safe bool) ([]pendingDoc, error) {
	res, err := split(buildDocument(e), s.limits, s.media, safe)
	if err != nil {
		return nil, err
	}
	docs := make([]pendingDoc, 0, len(res.Chunks)+1)
	for _, c := range res.Chunks {
		docs = append(docs, pendingDoc{op: bulkOp{Index: s.chunksIndex, ID: c.ID, Body: c.Body}, entry: e, safe: safe})
	}
	docs = append(docs, pendingDoc{op: bulkOp{Index: s.index, ID: res.Main.ID, Body: res.Main.Body}, entry: e, main: true, safe: safe})
	return docs, nil
}

// send writes batch. Documents rejected with 429 or 5xx are sent again up to maxItemAttempts times. When the cluster
// cannot be reached, the batch is retried until it can, or until the sink is stopped.
func (s *Sink) send(batch []*Entry) {
	var pending []pendingDoc
	for _, e := range batch {
		docs, err := s.prepare(e, false)
		if err != nil {
			s.count("failed")
			s.warn("prepare", "request log document could not be built", zap.String("request_id", e.RequestID), zap.Error(err))
			continue
		}
		pending = append(pending, docs...)
	}

	attempt := 0
	backoff := time.Second
	for len(pending) > 0 {
		var retry, fallback []pendingDoc
		transportFailed := false
		for _, part := range s.parts(pending) {
			ops := make([]bulkOp, len(part))
			for i, d := range part {
				ops[i] = d.op
			}
			res, err := s.st.Bulk(s.ctx, ops)
			if err != nil {
				if s.ctx.Err() != nil {
					s.failAll(part, "shutdown")
					continue
				}
				transportFailed = true
				s.setConnected(false)
				s.warn("bulk", "request log bulk request failed, retrying", zap.Error(err))
				retry = append(retry, part...)
				continue
			}
			s.setConnected(true)
			for i, r := range res {
				d := part[i]
				switch {
				case r.Status < 300 || r.Status == http.StatusConflict:
					s.indexed(d)
				case r.Status == http.StatusTooManyRequests || r.Status >= 500:
					retry = append(retry, d)
				case d.main && !d.safe && isMappingError(r.Type):
					docs, err := s.prepare(d.entry, true)
					if err != nil {
						s.failed(d, r)
						continue
					}
					s.log.Debug("request log document stored with raw bodies after a mapping error",
						zap.String("event_id", d.entry.EventID), zap.String("reason", r.Reason))
					fallback = append(fallback, docs...)
				default:
					s.failed(d, r)
				}
			}
		}
		pending = append(retry, fallback...)
		if len(retry) == 0 {
			continue
		}
		if !transportFailed {
			if attempt++; attempt >= maxItemAttempts {
				s.failAll(pending, "retries exhausted")
				break
			}
		}
		if !s.sleep(backoff) {
			s.failAll(pending, "shutdown")
			break
		}
		backoff = min(backoff*2, maxBackoff)
	}
}

// parts cuts docs into bulk requests of about flushBytes.
func (s *Sink) parts(docs []pendingDoc) [][]pendingDoc {
	var out [][]pendingDoc
	start, size := 0, 0
	for i, d := range docs {
		n := len(d.op.Body) + 128
		if i > start && size+n > s.flushBytes {
			out = append(out, docs[start:i])
			start, size = i, 0
		}
		size += n
	}
	if start < len(docs) {
		out = append(out, docs[start:])
	}
	return out
}

func isMappingError(typ string) bool {
	switch typ {
	case "mapper_parsing_exception", "document_parsing_exception", "illegal_argument_exception", "mapper_exception":
		return true
	}
	return false
}

func (s *Sink) indexed(d pendingDoc) {
	s.countDoc(d, "indexed")
	if d.main {
		s.count("indexed")
	}
}

func (s *Sink) failed(d pendingDoc, r bulkResult) {
	s.countDoc(d, "failed")
	if d.main {
		s.count("failed")
	}
	s.warn("document", "request log document rejected",
		zap.String("event_id", d.entry.EventID), zap.String("index", d.op.Index),
		zap.Int("status", r.Status), zap.String("type", r.Type), zap.String("reason", r.Reason))
}

func (s *Sink) failAll(docs []pendingDoc, reason string) {
	for _, d := range docs {
		s.failed(d, bulkResult{Reason: reason})
	}
}

func (s *Sink) count(result string) {
	if s.m != nil {
		s.m.RequestLogEntries.WithLabelValues(result).Inc()
	}
}

func (s *Sink) countDoc(d pendingDoc, result string) {
	if s.m == nil {
		return
	}
	typ := "chunk"
	if d.main {
		typ = "main"
	}
	s.m.RequestLogDocuments.WithLabelValues(typ, result).Inc()
}

func (s *Sink) setQueueGauge() {
	if s.m != nil {
		s.m.RequestLogQueueBytes.Set(float64(s.queued))
	}
}

func (s *Sink) setConnected(ok bool) {
	if s.m == nil {
		return
	}
	if ok {
		s.m.RequestLogConnected.Set(1)
	} else {
		s.m.RequestLogConnected.Set(0)
	}
}

// warn logs at most once per warnInterval for each key, so an unreachable cluster does not flood the log.
func (s *Sink) warn(key, msg string, fields ...zap.Field) {
	s.warnMu.Lock()
	now := time.Now()
	if t, ok := s.lastWarn[key]; ok && now.Sub(t) < warnInterval {
		s.warnMu.Unlock()
		return
	}
	s.lastWarn[key] = now
	s.warnMu.Unlock()
	s.log.Warn(msg, fields...)
}
