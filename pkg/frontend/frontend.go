// Package frontend implements the client-facing HTTP server: OpenAI-compatible routes, authentication, structured
// request logs, a separate listener for health and Prometheus metrics, and SSE streaming passthrough for chat
// completions.
package frontend

import (
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"slices"
	"sort"
	"sync"
	"time"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/metrics"
	"github.com/robcowart/aiproxy/pkg/reqlog"
	"github.com/robcowart/aiproxy/pkg/schema"
	"go.uber.org/zap"
)

// modelsCacheTTL bounds how long per-pool /v1/models metadata is cached before the frontend re-probes the backend.
const modelsCacheTTL = 60 * time.Second

// modelsProbeTimeout bounds a single backend /v1/models probe.
const modelsProbeTimeout = 5 * time.Second

type modelsCacheEntry struct {
	info      schema.ModelInfo
	backendID string
	expiry    time.Time
}

// Frontend is the aiproxy HTTP server.
type Frontend struct {
	cfg     *config.Config
	pools   *backend.Registry
	fwd     *backend.Forwarder
	log     *zap.Logger
	metrics *metrics.Metrics
	handler http.Handler
	observe http.Handler

	keepalive time.Duration

	modelsMu    sync.Mutex
	modelsCache map[string]modelsCacheEntry

	reqlog         RequestLog
	trustedProxies []netip.Prefix
}

// NewFrontend wires routes, middleware, and dependencies.
func NewFrontend(cfg *config.Config, pools *backend.Registry, fwd *backend.Forwarder, log *zap.Logger, m *metrics.Metrics) *Frontend {
	if log == nil {
		log = zap.NewNop()
	}
	f := &Frontend{
		cfg:         cfg,
		pools:       pools,
		fwd:         fwd,
		log:         log,
		metrics:     m,
		keepalive:   cfg.Server.StreamKeepaliveDuration(),
		modelsCache: make(map[string]modelsCacheEntry),
	}
	f.trustedProxies, _ = cfg.Server.TrustedProxyPrefixes()
	f.handler = f.buildHandler()
	f.observe = f.buildObserveHandler()
	return f
}

// Handler returns the API handler (auth + logging + routes). It does not serve /health or /metrics.
func (f *Frontend) Handler() http.Handler { return f.handler }

// ObserveHandler returns the handler for GET /health and GET /metrics. It does not require the API key.
func (f *Frontend) ObserveHandler() http.Handler { return f.observe }

// Addr returns the API host:port string derived from config.
func (f *Frontend) Addr() string {
	return fmt.Sprintf("%s:%d", f.cfg.Server.Host, f.cfg.Server.Port)
}

// ObserveAddr returns the host:port string for /health and /metrics.
func (f *Frontend) ObserveAddr() string {
	return fmt.Sprintf("%s:%d", f.cfg.Server.Host, f.cfg.Server.MetricsPort)
}

// ShutdownTimeout bounds how long the server waits for in-flight requests to complete during graceful shutdown.
const ShutdownTimeout = 10 * time.Second

// ListenAndServe starts the API listener and the health/metrics listener, and blocks until ctx is cancelled or a
// listener fails. Both ports are bound before either accepts a connection. On exit both servers are shut down
// gracefully within ShutdownTimeout.
func (f *Frontend) ListenAndServe(ctx context.Context) error {
	apiLn, err := net.Listen("tcp", f.Addr())
	if err != nil {
		return fmt.Errorf("api listener: %w", err)
	}
	obsLn, err := net.Listen("tcp", f.ObserveAddr())
	if err != nil {
		_ = apiLn.Close()
		return fmt.Errorf("metrics listener: %w", err)
	}

	apiSrv := f.newHTTPServer(f.Addr(), f.handler)
	obsSrv := f.newHTTPServer(f.ObserveAddr(), f.observe)

	errCh := make(chan error, 2)
	f.serve(errCh, apiSrv, apiLn, "api")
	f.serve(errCh, obsSrv, obsLn, "metrics")

	var serveErr error
	select {
	case <-ctx.Done():
		f.log.Info("shutdown requested")
	case err := <-errCh:
		serveErr = err
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), ShutdownTimeout)
	defer cancel()
	for _, srv := range []*http.Server{apiSrv, obsSrv} {
		if err := srv.Shutdown(shutdownCtx); err != nil {
			f.log.Warn("graceful shutdown error", zap.String("addr", srv.Addr), zap.Error(err))
		}
	}
	return serveErr
}

func (f *Frontend) newHTTPServer(addr string, h http.Handler) *http.Server {
	srv := &http.Server{
		Addr:              addr,
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
	}
	if f.cfg.Server.TLS.Enabled {
		srv.TLSConfig = &tls.Config{MinVersion: tls.VersionTLS12}
	}
	return srv
}

func (f *Frontend) serve(errCh chan<- error, srv *http.Server, ln net.Listener, name string) {
	go func() {
		f.log.Info("http listener starting",
			zap.String("name", name),
			zap.String("addr", srv.Addr),
			zap.Bool("tls", f.cfg.Server.TLS.Enabled))
		var err error
		if f.cfg.Server.TLS.Enabled {
			err = srv.ServeTLS(ln, f.cfg.Server.TLS.CertFile, f.cfg.Server.TLS.KeyFile)
		} else {
			err = srv.Serve(ln)
		}
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- fmt.Errorf("%s listener: %w", name, err)
		}
	}()
}

func (f *Frontend) buildHandler() http.Handler {
	mux := http.NewServeMux()
	// /v1 is the OpenAI base, /api/v1 the OpenRouter base, and llama-server also serves the routes without a prefix.
	for _, prefix := range []string{"/v1", "/api/v1", ""} {
		mux.Handle("GET "+prefix+"/models", http.HandlerFunc(f.handleListModels))
		mux.Handle("POST "+prefix+"/chat/completions", http.HandlerFunc(f.handleChatCompletions))
		mux.Handle("POST "+prefix+"/embeddings", http.HandlerFunc(f.handleEmbeddings))
		mux.Handle("POST "+prefix+"/rerank", http.HandlerFunc(f.handleRerank))
		mux.Handle("POST "+prefix+"/reranking", http.HandlerFunc(f.handleRerank))
		mux.Handle("GET "+prefix+"/models/{id...}", http.HandlerFunc(f.handleModel))
	}
	// Unprefixed /completions is llama-server's native completion API, so only the OpenAI form is served.
	mux.Handle("POST /v1/completions", f.handleNative(completionsRoute))
	mux.Handle("POST /api/v1/completions", f.handleNative(completionsRoute))
	mux.Handle("POST /tokenize", f.handleNative(tokenizeRoute))
	mux.Handle("POST /detokenize", f.handleNative(detokenizeRoute))
	mux.Handle("POST /apply-template", f.handleNative(templateRoute))
	mux.Handle("GET /props", http.HandlerFunc(f.handleProps))
	mux.Handle("POST /infill", http.HandlerFunc(f.handleInfill))

	var h http.Handler = mux
	h = requireAPIKey(f.cfg.Server.APIKey, nil, h)
	h = f.requestLogger(h, true)
	return h
}

// buildObserveHandler serves liveness and Prometheus metrics with no API key. It is bound to server.metrics_port.
func (f *Frontend) buildObserveHandler() http.Handler {
	mux := http.NewServeMux()
	mux.Handle("GET /health", http.HandlerFunc(f.handleHealth))
	if f.metrics != nil {
		mux.Handle("GET /metrics", f.metrics.Handler())
	}
	return f.requestLogger(mux, false)
}

// requestLogger wraps h with a structured zap access log. With capture set, requests to routes the request log
// wants are also handed to it.
func (f *Frontend) requestLogger(h http.Handler, capture bool) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		id := requestID(r)
		w.Header().Set("X-Request-Id", id)
		r = r.WithContext(backend.WithRequestID(r.Context(), id))
		rw := &respRecorder{ResponseWriter: w, status: http.StatusOK}
		var c *captured
		if capture && f.reqlog != nil {
			if route := routeName(r.URL.Path); f.reqlog.Wants(route) {
				c = &captured{route: route, bodies: f.reqlog.Bodies(), eventID: reqlog.NewEventID(start)}
				rw.capture = c
				if r.Body != nil {
					r.Body = &captureBody{ReadCloser: r.Body, c: c}
				}
			}
		}
		h.ServeHTTP(rw, r)
		end := time.Now()
		fields := []zap.Field{
			zap.String("request_id", id),
			zap.String("method", r.Method),
			zap.String("path", r.URL.Path),
			zap.String("client", r.RemoteAddr),
			zap.Int("status", rw.status),
			zap.Int("bytes", rw.bytes),
			zap.Duration("duration", end.Sub(start)),
		}
		if rw.usage != nil {
			fields = append(fields,
				zap.Int("prompt_tokens", rw.usage.PromptTokens),
				zap.Int("completion_tokens", rw.usage.CompletionTokens),
			)
		}
		if c != nil {
			fields = append(fields, zap.String("event_id", c.eventID))
		}
		f.log.Info("client request", fields...)
		if c != nil {
			f.reqlog.Log(f.buildEntry(r, rw, c, id, start, end))
		}
	})
}

// requestID returns the client X-Request-Id when it is short printable ASCII, else a new random id.
func requestID(r *http.Request) string {
	if id := r.Header.Get("X-Request-Id"); id != "" && len(id) <= 128 {
		printable := true
		for _, c := range []byte(id) {
			if c < 0x21 || c > 0x7e {
				printable = false
				break
			}
		}
		if printable {
			return id
		}
	}
	var b [16]byte
	_, _ = rand.Read(b[:])
	return "req-" + hex.EncodeToString(b[:])
}

type respRecorder struct {
	http.ResponseWriter
	status      int
	bytes       int
	wroteHeader bool
	usage       *schema.Usage
	capture     *captured
}

// setUsage records the token usage for this response so the access-log middleware can include it. nil is ignored so
// handlers can call it unconditionally.
func (r *respRecorder) setUsage(u *schema.Usage) {
	if u == nil {
		return
	}
	r.usage = u
}

func (r *respRecorder) WriteHeader(code int) {
	if !r.wroteHeader {
		r.status = code
		r.wroteHeader = true
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *respRecorder) Write(b []byte) (int, error) {
	if !r.wroteHeader {
		r.status = http.StatusOK
		r.wroteHeader = true
	}
	n, err := r.ResponseWriter.Write(b)
	r.bytes += n
	if r.capture != nil {
		r.capture.response(b[:n])
	}
	return n, err
}

// Flush passes the Flush call through when the underlying ResponseWriter implements http.Flusher, which is required for
// SSE streaming.
func (r *respRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// handleHealth is a simple liveness probe for the proxy itself.
func (f *Frontend) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

// handleListModels aggregates model metadata across all pools into an OpenAI /v1/models response, enriching each entry
// with the `created` timestamp and any provider-specific `meta` block returned by the backend (e.g., llama.cpp).
// Metadata is cached per pool with modelsCacheTTL; on probe failure the response falls back to the minimal {id, object,
// owned_by} entry.
func (f *Frontend) handleListModels(w http.ResponseWriter, r *http.Request) {
	type resp struct {
		Object string             `json:"object"`
		Data   []schema.ModelInfo `json:"data"`
	}
	out := resp{Object: "list", Data: make([]schema.ModelInfo, 0, len(f.pools.All()))}
	for _, p := range f.pools.All() {
		out.Data = append(out.Data, f.resolveModelInfo(r.Context(), p))
	}
	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].ID < out.Data[j].ID })
	writeJSON(w, http.StatusOK, out)
}

// resolveModelInfo returns cached metadata for a pool if fresh, otherwise probes the backend once and caches the result
// (success or fallback).
func (f *Frontend) resolveModelInfo(ctx context.Context, p *backend.Pool) schema.ModelInfo {
	return f.cachedModel(ctx, p).info
}

// backendModelID returns the id the backend uses for the pool's model.
func (f *Frontend) backendModelID(ctx context.Context, p *backend.Pool) string {
	return f.cachedModel(ctx, p).backendID
}

func (f *Frontend) cachedModel(ctx context.Context, p *backend.Pool) modelsCacheEntry {
	now := time.Now()
	f.modelsMu.Lock()
	if ent, ok := f.modelsCache[p.Model]; ok && now.Before(ent.expiry) {
		f.modelsMu.Unlock()
		return ent
	}
	f.modelsMu.Unlock()

	info, backendID := f.fetchModelInfo(ctx, p)
	ent := modelsCacheEntry{info: info, backendID: backendID, expiry: time.Now().Add(modelsCacheTTL)}

	f.modelsMu.Lock()
	f.modelsCache[p.Model] = ent
	f.modelsMu.Unlock()
	return ent
}

// fetchModelInfo probes one healthy backend instance in the pool for its models listing, extracts the entry matching
// the pool's configured model, and adds what the backend's detail endpoint reports. Pool config overrides come last,
// so they also apply to the minimal fallback returned when probing fails.
func (f *Frontend) fetchModelInfo(ctx context.Context, p *backend.Pool) (schema.ModelInfo, string) {
	inst := p.FirstHealthy()
	info, backendID := f.probeModels(ctx, p, inst)
	if d, ok := p.Translator.(schema.ModelDetailer); ok && inst != nil {
		f.applyDetails(ctx, p, inst, d, &info, backendID)
	}
	if p.Endpoint != config.EndpointChatCompletions {
		info.DefaultParameters = nil
	}
	info.SetInputModalities(p.Inputs)
	if p.ContextLength > 0 {
		info.ContextLength = p.ContextLength
		if info.TopProvider != nil {
			info.TopProvider.ContextLength = p.ContextLength
		}
	}
	if p.MaxCompletionTokens > 0 {
		if info.TopProvider == nil {
			info.TopProvider = &schema.ModelTopProvider{}
		}
		info.TopProvider.MaxCompletionTokens = p.MaxCompletionTokens
	}
	info.FinishLimits()
	return info, backendID
}

// probeModels returns the pool's entry from the backend listing and the id the backend uses for it.
func (f *Frontend) probeModels(ctx context.Context, p *backend.Pool, inst *backend.Instance) (schema.ModelInfo, string) {
	fallback := schema.ModelInfo{ID: p.Model, Object: "model", OwnedBy: string(p.Schema)}
	if inst == nil {
		return fallback, p.Model
	}
	breq, err := p.Translator.ModelsBackendRequest()
	if err != nil {
		return fallback, p.Model
	}
	body, ok := f.probe(ctx, p, inst, breq)
	if !ok {
		return fallback, p.Model
	}
	models, err := p.Translator.ModelsResponseFromBytes(body)
	if err != nil {
		f.log.Debug("models probe parse failed",
			zap.String("pool", p.Model), zap.String("instance", inst.URL), zap.Error(err))
		return fallback, p.Model
	}
	if m, ok := selectModel(models, p.Model); ok {
		backendID := m.ID
		m.ID = p.Model
		m.Aliases = nil
		if m.Object == "" {
			m.Object = "model"
		}
		if m.OwnedBy == "" {
			m.OwnedBy = string(p.Schema)
		}
		return m, backendID
	}
	return fallback, p.Model
}

func (f *Frontend) applyDetails(ctx context.Context, p *backend.Pool, inst *backend.Instance, d schema.ModelDetailer, info *schema.ModelInfo, backendID string) {
	breq, err := d.ModelDetailsRequest(backendID)
	if err != nil {
		return
	}
	body, ok := f.probe(ctx, p, inst, breq)
	if !ok {
		return
	}
	if err := d.ApplyModelDetails(info, body); err != nil {
		f.log.Debug("model details parse failed",
			zap.String("pool", p.Model), zap.String("instance", inst.URL), zap.Error(err))
	}
}

// probe issues one bounded out-of-band request and returns the body of a successful response.
func (f *Frontend) probe(ctx context.Context, p *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest) ([]byte, bool) {
	probeCtx, cancel := context.WithTimeout(ctx, modelsProbeTimeout)
	defer cancel()
	resp, finish, err := f.fwd.Do(probeCtx, p, inst, breq)
	if err != nil {
		return nil, false
	}
	defer func() { _ = resp.Body.Close() }()
	defer finish(nil)
	body, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode >= 400 {
		return nil, false
	}
	return body, true
}

// selectModel picks the backend ModelInfo entry that corresponds to the pool's configured model name. It first
// looks for an exact id match, then for a match on any advertised alias. When the backend reports exactly one model
// (common with llama.cpp and Ollama) it falls through to that entry so a suffixed id without aliases still surfaces
// metadata.
func selectModel(models []schema.ModelInfo, want string) (schema.ModelInfo, bool) {
	for _, m := range models {
		if m.ID == want {
			return m, true
		}
	}
	for _, m := range models {
		if slices.Contains(m.Aliases, want) {
			return m, true
		}
	}
	if len(models) == 1 {
		return models[0], true
	}
	return schema.ModelInfo{}, false
}
