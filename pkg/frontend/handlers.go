package frontend

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"time"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/reqlog"
	"github.com/robcowart/aiproxy/pkg/schema"
)

// chatAttempt is one pool tried for a chat request.
type chatAttempt struct {
	pool     *backend.Pool
	inst     *backend.Instance
	req      schema.ChatRequest
	optedOut bool
	breq     *schema.BackendRequest
}

// chatFailure is a failed chat attempt. retry means the next model in the fallback list may still succeed.
type chatFailure struct {
	status int
	code   string
	msg    string
	body   []byte
	retry  bool
}

func (c *chatFailure) object() json.RawMessage {
	if c.body != nil {
		return backendErrorObject(c.status, c.body)
	}
	return errorObject(c.status, c.code, c.msg)
}

func (c *chatFailure) write(w http.ResponseWriter) {
	if c.body != nil {
		proxyError(w, c.status, c.body)
		return
	}
	writeError(w, c.status, c.code, c.msg)
}

// chatCandidates returns model followed by the OpenRouter models fallback list, without blanks or repeats.
func chatCandidates(req *schema.ChatRequest) []string {
	var out []string
	for _, m := range append([]string{req.Model}, req.Models...) {
		if m != "" && !slices.Contains(out, m) {
			out = append(out, m)
		}
	}
	return out
}

func (f *Frontend) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req schema.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("parse body: %v", err))
		return
	}
	schema.NormalizeChatRequest(&req)
	candidates := chatCandidates(&req)
	if len(candidates) == 0 {
		writeError(w, http.StatusBadRequest, "invalid_request", "model is required")
		return
	}
	req.Models = nil

	ctx := r.Context()
	var sse *sseWriter
	defer func() {
		if sse != nil {
			sse.close()
		}
	}()
	var fail *chatFailure
	for i, model := range candidates {
		last := i == len(candidates)-1
		a, fl := f.prepareChat(r, req, model)
		if fl != nil {
			noteAttempt(w, reqlog.Attempt{Model: model, Status: fl.status, Error: fl.code})
			fail = fl
			if fl.retry && !last {
				continue
			}
			break
		}
		switch {
		case a.req.Stream && sse == nil:
			var ok bool
			if sse, ok = newSSEWriter(w); !ok {
				a.pool.Release(a.inst)
				writeError(w, http.StatusInternalServerError, "no_flusher", "streaming not supported")
				return
			}
			sse.keepalive(f.keepalive)
		case !a.req.Stream && sse != nil:
			if !sse.beforeOpen(func() {}) {
				a.pool.Release(a.inst)
				sse.data(errorChunk(streamMeta{Model: model}, errorObject(http.StatusBadRequest, "invalid_request", "fallback model does not stream")))
				return
			}
			sse.close()
			sse = nil
		}

		start := time.Now()
		resp, finish, err := f.fwd.Do(ctx, a.pool, a.inst, a.breq)
		attempt := reqlog.Attempt{Model: model, Pool: a.pool.Model, Instance: a.inst.URL}
		if err != nil {
			a.pool.Release(a.inst)
			attempt.Status, attempt.Error = http.StatusBadGateway, err.Error()
			noteAttempt(w, attempt)
			fail = &chatFailure{status: http.StatusBadGateway, code: "backend_error", msg: err.Error(), retry: true}
			if ctx.Err() != nil {
				return
			}
			continue
		}
		if !last && (resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500) {
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			finish(nil)
			a.pool.Release(a.inst)
			f.observeClient(a.pool, "chat_completions", resp.StatusCode, start)
			attempt.Status = resp.StatusCode
			noteAttempt(w, attempt)
			fail = &chatFailure{status: resp.StatusCode, body: body, retry: true}
			continue
		}
		attempt.Status = resp.StatusCode
		noteAttempt(w, attempt)
		noteTarget(w, a.pool, a.inst)
		noteOverrides(w, a.pool)
		f.serveChat(ctx, w, sse, a, resp, finish, start)
		_ = resp.Body.Close()
		a.pool.Release(a.inst)
		return
	}

	if sse == nil {
		fail.write(w)
		return
	}
	if !sse.beforeOpen(func() { fail.write(w) }) {
		sse.data(errorChunk(streamMeta{ID: backend.RequestID(ctx), Model: req.Model}, fail.object()))
	}
}

// prepareChat resolves model to a pool and instance and builds the backend request. On success the caller must
// release the instance.
func (f *Frontend) prepareChat(r *http.Request, req schema.ChatRequest, model string) (*chatAttempt, *chatFailure) {
	pool, fl := f.lookupPool(model, config.EndpointChatCompletions)
	if fl != nil {
		return nil, fl
	}
	inst, err := pool.Pick(sessionKey(r, pool.Model))
	if err != nil {
		return nil, &chatFailure{status: http.StatusServiceUnavailable, code: "no_backend", msg: err.Error(), retry: true}
	}
	a := &chatAttempt{pool: pool, inst: inst, req: req}
	fl = f.buildChatRequest(a, model)
	if fl != nil {
		pool.Release(inst)
		return nil, fl
	}
	return a, nil
}

func (f *Frontend) buildChatRequest(a *chatAttempt, model string) *chatFailure {
	a.req.Model = model
	extras := a.pool.ApplyChatOverrides(&a.req)
	if a.req.Stream {
		normalized, optedOut, err := schema.NormalizeStreamOptions(a.req.StreamOptions)
		if err != nil {
			return &chatFailure{status: http.StatusBadRequest, code: "invalid_request", msg: err.Error()}
		}
		a.req.StreamOptions = normalized
		a.optedOut = optedOut
	}
	breq, err := a.pool.Translator.ChatBackendRequest(&a.req)
	if errors.Is(err, schema.ErrUnsupportedContent) {
		return &chatFailure{status: http.StatusBadRequest, code: "unsupported_content", msg: err.Error(), retry: true}
	}
	if err != nil {
		return &chatFailure{status: http.StatusInternalServerError, code: "translate_request", msg: err.Error()}
	}
	if len(extras) > 0 {
		merged, err := backend.MergeBodyExtras(breq.Body, extras)
		if err != nil {
			return &chatFailure{status: http.StatusInternalServerError, code: "translate_request", msg: err.Error()}
		}
		breq.Body = merged
	}
	a.breq = breq
	return nil
}

// serveChat writes the response of the attempt that is used, streamed or not.
func (f *Frontend) serveChat(ctx context.Context, w http.ResponseWriter, sse *sseWriter, a *chatAttempt, resp *http.Response, finish func(*schema.Usage), start time.Time) {
	pool, inst := a.pool, a.inst
	if !a.req.Stream {
		var loggedUsage *schema.Usage
		defer func() { finish(loggedUsage) }()
		f.observeClient(pool, "chat_completions", resp.StatusCode, start)
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			writeError(w, http.StatusBadGateway, "backend_read", err.Error())
			return
		}
		if resp.StatusCode >= 400 {
			proxyError(w, resp.StatusCode, body)
			return
		}
		parsed, err := pool.Translator.ChatResponseFromBytes(body)
		if err != nil {
			writeError(w, http.StatusBadGateway, "translate_response", err.Error())
			return
		}
		finishChatResponse(w, parsed, pool, a.req.ExcludeReasoning())
		loggedUsage = parsed.Usage
		f.observeTokens(pool, inst, "chat_completions", parsed.Usage)
		recordUsage(w, parsed.Usage)
		writeJSON(w, http.StatusOK, parsed)
		return
	}

	if f.metrics != nil {
		f.metrics.StreamActive.WithLabelValues(pool.Model).Inc()
		defer f.metrics.StreamActive.WithLabelValues(pool.Model).Dec()
	}
	meta := streamMeta{ID: backend.RequestID(ctx), Model: a.req.Model}
	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(resp.Body)
		if !sse.beforeOpen(func() { proxyError(w, resp.StatusCode, body) }) {
			sse.data(errorChunk(meta, backendErrorObject(resp.StatusCode, body)))
		}
		finish(nil)
		return
	}
	f.streamChat(ctx, sse, w, a, resp.Body, meta, finish)
}

// finishChatResponse sets the OpenRouter provider field and drops reasoning the client excluded.
func finishChatResponse(w http.ResponseWriter, resp *schema.ChatResponse, pool *backend.Pool, exclude bool) {
	resp.Extra = resp.Extra.With("provider", string(pool.Schema))
	if exclude {
		for i := range resp.Choices {
			noteExcludedReasoning(w, resp.Choices[i].Index, resp.Choices[i].Message.ReasoningContent)
			resp.Choices[i].Message.ReasoningContent = ""
		}
	}
}

// finishChatChunk is finishChatResponse for one stream chunk.
func finishChatChunk(w http.ResponseWriter, c []byte, pool *backend.Pool, exclude bool) []byte {
	var chunk schema.ChatStreamChunk
	if json.Unmarshal(c, &chunk) != nil {
		return c
	}
	chunk.Extra = chunk.Extra.With("provider", string(pool.Schema))
	if exclude {
		for i := range chunk.Choices {
			noteExcludedReasoning(w, chunk.Choices[i].Index, chunk.Choices[i].Delta.ReasoningContent)
			chunk.Choices[i].Delta.ReasoningContent = ""
		}
	}
	out, err := json.Marshal(chunk)
	if err != nil {
		return c
	}
	return out
}

func (f *Frontend) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	var req schema.EmbeddingsRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("parse body: %v", err))
		return
	}
	pool := f.resolvePool(w, req.Model, config.EndpointEmbeddings)
	if pool == nil {
		return
	}

	inst, err := pool.Pick(sessionKey(r, pool.Model))
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "no_backend", err.Error())
		return
	}
	defer pool.Release(inst)
	noteTarget(w, pool, inst)

	breq, err := pool.Translator.EmbeddingsBackendRequest(&req)
	if writeTranslateErr(w, err) {
		return
	}
	body, finish := f.doAndRead(r.Context(), pool, inst, breq, w, "embeddings")
	if body == nil {
		return
	}
	var loggedUsage *schema.Usage
	defer func() { finish(loggedUsage) }()
	parsed, err := pool.Translator.EmbeddingsResponseFromBytes(body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "translate_response", err.Error())
		return
	}
	loggedUsage = parsed.Usage
	f.observeTokens(pool, inst, "embeddings", parsed.Usage)
	recordUsage(w, parsed.Usage)
	writeJSON(w, http.StatusOK, parsed)
}

func (f *Frontend) handleRerank(w http.ResponseWriter, r *http.Request) {
	var req schema.RerankRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("parse body: %v", err))
		return
	}
	pool := f.resolvePool(w, req.Model, config.EndpointRerank)
	if pool == nil {
		return
	}

	inst, err := pool.Pick(sessionKey(r, pool.Model))
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "no_backend", err.Error())
		return
	}
	defer pool.Release(inst)
	noteTarget(w, pool, inst)

	breq, err := pool.Translator.RerankBackendRequest(&req)
	if writeTranslateErr(w, err) {
		return
	}
	body, finish := f.doAndRead(r.Context(), pool, inst, breq, w, "rerank")
	if body == nil {
		return
	}
	var loggedUsage *schema.Usage
	defer func() { finish(loggedUsage) }()
	parsed, err := pool.Translator.RerankResponseFromBytes(body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "translate_response", err.Error())
		return
	}
	loggedUsage = parsed.Usage
	f.observeTokens(pool, inst, "rerank", parsed.Usage)
	recordUsage(w, parsed.Usage)
	writeJSON(w, http.StatusOK, parsed)
}

// handleInfill is a byte-for-byte pass-through of llama.cpp's native /infill endpoint. The request body is forwarded
// verbatim to the backend's /infill, and the backend's response (status code, Content-Type, and body bytes) is
// returned to the client unchanged so the wire shape matches llama.cpp exactly. Streaming responses are passed
// through as-is — no [DONE] sentinel is appended (llama.cpp's /infill does not emit one). Token usage is extracted
// best-effort from the response (tokens_evaluated/tokens_predicted) for metrics and access-log fields without ever
// modifying the wire bytes.
func (f *Frontend) handleInfill(w http.ResponseWriter, r *http.Request) {
	reqBody, err := io.ReadAll(r.Body)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("read body: %v", err))
		return
	}
	var probe struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}
	if err := json.Unmarshal(reqBody, &probe); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("parse body: %v", err))
		return
	}
	pool := f.resolvePool(w, probe.Model, config.EndpointInfill)
	if pool == nil {
		return
	}
	inst, err := pool.Pick(sessionKey(r, pool.Model))
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "no_backend", err.Error())
		return
	}
	defer pool.Release(inst)
	noteTarget(w, pool, inst)

	breq := &schema.BackendRequest{
		Method: http.MethodPost,
		Path:   "/infill",
		Body:   reqBody,
	}

	ctx := r.Context()
	if !probe.Stream {
		f.passthroughInfill(ctx, w, pool, inst, breq)
		return
	}
	f.streamInfill(ctx, w, pool, inst, breq)
}

// passthroughInfill issues a non-streaming /infill backend call and writes the backend's status, Content-Type, and
// body bytes to the client unchanged. Token usage is extracted side-channel for metrics and the access-log line.
func (f *Frontend) passthroughInfill(ctx context.Context, w http.ResponseWriter, pool *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest) {
	start := time.Now()
	resp, finish, err := f.fwd.Do(ctx, pool, inst, breq)
	if err != nil {
		writeError(w, http.StatusBadGateway, "backend_error", err.Error())
		return
	}
	defer resp.Body.Close()
	var loggedUsage *schema.Usage
	defer func() { finish(loggedUsage) }()

	f.observeClient(pool, "infill", resp.StatusCode, start)

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "backend_read", err.Error())
		return
	}

	loggedUsage = parseInfillUsageJSON(body)
	f.observeTokens(pool, inst, "infill", loggedUsage)
	recordUsage(w, loggedUsage)

	if ct := resp.Header.Get("Content-Type"); ct != "" {
		w.Header().Set("Content-Type", ct)
	} else {
		w.Header().Set("Content-Type", "application/json")
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(body)
}

// streamInfill issues a streaming /infill backend call and copies the response bytes verbatim to the client. The
// backend body is tee'd through an SSE scanner running in a goroutine to extract token usage from the final
// stop:true frame; the wire bytes reaching the client are never altered. No [DONE] sentinel is appended.
func (f *Frontend) streamInfill(ctx context.Context, w http.ResponseWriter, pool *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest) {
	if f.metrics != nil {
		f.metrics.StreamActive.WithLabelValues(pool.Model).Inc()
		defer f.metrics.StreamActive.WithLabelValues(pool.Model).Dec()
	}
	start := time.Now()
	resp, finish, err := f.fwd.Do(ctx, pool, inst, breq)
	if err != nil {
		writeError(w, http.StatusBadGateway, "backend_error", err.Error())
		return
	}
	defer resp.Body.Close()

	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "no_flusher", "streaming not supported")
		finish(nil)
		return
	}

	f.observeClient(pool, "infill", resp.StatusCode, start)

	if ct := resp.Header.Get("Content-Type"); ct != "" {
		w.Header().Set("Content-Type", ct)
	} else {
		w.Header().Set("Content-Type", "text/event-stream")
	}
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(resp.StatusCode)

	pr, pw := io.Pipe()
	usageCh := make(chan *schema.Usage, 1)
	go func() {
		usageCh <- scanInfillStreamUsage(pr)
		_ = pr.Close()
	}()

	fw := &flushingWriter{w: w, flusher: flusher}
	_, _ = io.Copy(fw, io.TeeReader(resp.Body, pw))
	_ = pw.Close()

	loggedUsage := <-usageCh
	if loggedUsage != nil {
		f.observeTokens(pool, inst, "infill", loggedUsage)
		recordUsage(w, loggedUsage)
	}
	finish(loggedUsage)
}

// flushingWriter writes bytes through to w and calls flusher.Flush() after each successful write so SSE chunks reach
// the client immediately. It does not modify the bytes in any way.
type flushingWriter struct {
	w       io.Writer
	flusher http.Flusher
}

func (fw *flushingWriter) Write(p []byte) (int, error) {
	n, err := fw.w.Write(p)
	if n > 0 && fw.flusher != nil {
		fw.flusher.Flush()
	}
	return n, err
}

// parseInfillUsageJSON extracts token usage from a llama.cpp /infill non-stream JSON body. Returns nil when the body
// is not valid JSON or carries no token counts; this is intentionally best-effort and never alters the response.
func parseInfillUsageJSON(body []byte) *schema.Usage {
	var probe struct {
		TokensEvaluated int `json:"tokens_evaluated"`
		TokensPredicted int `json:"tokens_predicted"`
	}
	if err := json.Unmarshal(body, &probe); err != nil {
		return nil
	}
	if probe.TokensEvaluated == 0 && probe.TokensPredicted == 0 {
		return nil
	}
	return &schema.Usage{
		PromptTokens:     probe.TokensEvaluated,
		CompletionTokens: probe.TokensPredicted,
		TotalTokens:      probe.TokensEvaluated + probe.TokensPredicted,
	}
}

// scanInfillStreamUsage drains an SSE stream tee'd from a llama.cpp /infill stream response and returns the usage
// recorded by the final stop:true frame, or nil if no such frame was observed. It never writes back to the client.
func scanInfillStreamUsage(r io.Reader) *schema.Usage {
	sse := schema.NewSSEScanner(r)
	var last *schema.Usage
	for {
		ev, err := sse.Next()
		if err != nil {
			return last
		}
		if ev == nil || len(ev.Data) == 0 {
			continue
		}
		var probe struct {
			Stop            bool `json:"stop"`
			TokensEvaluated int  `json:"tokens_evaluated"`
			TokensPredicted int  `json:"tokens_predicted"`
		}
		if err := json.Unmarshal(ev.Data, &probe); err != nil {
			continue
		}
		if probe.Stop && (probe.TokensEvaluated > 0 || probe.TokensPredicted > 0) {
			last = &schema.Usage{
				PromptTokens:     probe.TokensEvaluated,
				CompletionTokens: probe.TokensPredicted,
				TotalTokens:      probe.TokensEvaluated + probe.TokensPredicted,
			}
		}
	}
}

// writeTranslateErr maps an error from a translator's *BackendRequest builder to an HTTP response: 501 for
// schema.ErrUnsupportedEndpoint, 500 for anything else. Returns true when err was non-nil (and a response has been
// written), so callers can `if writeTranslateErr(w, err) { return }`.
func writeTranslateErr(w http.ResponseWriter, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, schema.ErrUnsupportedEndpoint) {
		writeError(w, http.StatusNotImplemented, "unsupported_endpoint", err.Error())
		return true
	}
	writeError(w, http.StatusInternalServerError, "translate_request", err.Error())
	return true
}

// resolvePool looks up the backend pool for model and verifies it serves endpoint. On mismatch it writes the
// appropriate error response (404 for unknown model, 400 for wrong endpoint) and returns nil.
func (f *Frontend) resolvePool(w http.ResponseWriter, model string, endpoint config.EndpointType) *backend.Pool {
	pool, fl := f.lookupPool(model, endpoint)
	if fl != nil {
		fl.write(w)
		return nil
	}
	return pool
}

func (f *Frontend) lookupPool(model string, endpoint config.EndpointType) (*backend.Pool, *chatFailure) {
	pool, ok := f.pools.Get(model)
	if !ok {
		return nil, &chatFailure{status: http.StatusNotFound, code: "model_not_found", msg: "unknown model: " + model, retry: true}
	}
	if pool.Endpoint != endpoint {
		return nil, &chatFailure{status: http.StatusBadRequest, code: "wrong_endpoint", msg: fmt.Sprintf("model %q serves %s", model, pool.Endpoint), retry: true}
	}
	return pool, nil
}

// doAndRead forwards a simple request-response backend call. On success it returns the response body and a finish
// closure the caller must invoke (typically via defer with the parsed *schema.Usage) to emit the backend access-log
// line. On any error path, it writes a response to w, emits finish(nil) internally, and returns (nil, nil).
func (f *Frontend) doAndRead(ctx context.Context, pool *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest, w http.ResponseWriter, endpoint string) ([]byte, func(*schema.Usage)) {
	start := time.Now()
	resp, finish, err := f.fwd.Do(ctx, pool, inst, breq)
	if err != nil {
		writeError(w, http.StatusBadGateway, "backend_error", err.Error())
		return nil, nil
	}
	defer resp.Body.Close()
	f.observeClient(pool, endpoint, resp.StatusCode, start)
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "backend_read", err.Error())
		finish(nil)
		return nil, nil
	}
	if resp.StatusCode >= 400 {
		proxyError(w, resp.StatusCode, body)
		finish(nil)
		return nil, nil
	}
	return body, finish
}

func (f *Frontend) observeClient(pool *backend.Pool, endpoint string, status int, start time.Time) {
	if f.metrics == nil {
		return
	}
	statusLabel := backend.HTTPStatusLabel(status)
	f.metrics.ClientRequests.WithLabelValues(pool.Model, endpoint, statusLabel).Inc()
	ms := float64(time.Since(start).Nanoseconds()) / float64(time.Millisecond)
	f.metrics.ClientRequestDuration.WithLabelValues(pool.Model, endpoint, statusLabel).Add(ms)
}

// observeTokens increments client- and backend-scoped token counters from a single canonical Usage. No-op when either
// metrics or usage is nil, or when inst is nil (callers may pass nil for paths without an attributable instance).
func (f *Frontend) observeTokens(pool *backend.Pool, inst *backend.Instance, endpoint string, u *schema.Usage) {
	if f.metrics == nil || u == nil {
		return
	}
	f.metrics.ClientPromptTokens.WithLabelValues(pool.Model, endpoint).Add(float64(u.PromptTokens))
	f.metrics.ClientCompletionTokens.WithLabelValues(pool.Model, endpoint).Add(float64(u.CompletionTokens))
	if inst != nil {
		f.metrics.BackendPromptTokens.WithLabelValues(pool.Model, inst.URL).Add(float64(u.PromptTokens))
		f.metrics.BackendCompletionTokens.WithLabelValues(pool.Model, inst.URL).Add(float64(u.CompletionTokens))
	}
}

// recordUsage stashes usage on the respRecorder (installed by requestLogger) so the access-log middleware can include
// token fields. Safely no-ops when w is not the expected recorder or usage is nil.
func recordUsage(w http.ResponseWriter, u *schema.Usage) {
	if u == nil {
		return
	}
	if rr, ok := w.(*respRecorder); ok {
		rr.setUsage(u)
	}
}

// sessionKey derives the sticky-session key from the request.
func sessionKey(r *http.Request, poolName string) string {
	if v := r.Header.Get("X-Session-Id"); v != "" {
		return "hdr:" + v + "|" + poolName
	}
	host, port, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
		port = ""
	}
	return "conn:" + host + ":" + port + "|" + poolName
}

// streamChat pipes a backend SSE chat stream through the pool's translator and writes canonical OpenAI SSE frames to
// the response. Every chunk is probed for Usage (last-wins across the stream); all three built-in translators emit
// cumulative final-chunk usage, so last-wins is correct. A canonical usage-only chunk (choices empty, usage populated)
// is forwarded to the client unless the client opted out; either way the observed Usage is recorded on the access
// log recorder and token counters after the stream closes. finish (from Forwarder.Do) is invoked when the stream
// terminates so the backend access-log line includes the final prompt_tokens/completion_tokens. A failure ends the
// stream with an error chunk and no [DONE].
func (f *Frontend) streamChat(ctx context.Context, sse *sseWriter, w http.ResponseWriter, a *chatAttempt, body io.ReadCloser, meta streamMeta, finish func(*schema.Usage)) {
	pool, inst := a.pool, a.inst
	exclude := a.req.ExcludeReasoning()
	reader, err := pool.Translator.NewChatStreamReader(body)
	if err != nil {
		sse.data(errorChunk(meta, errorObject(http.StatusBadGateway, "stream_error", err.Error())))
		finish(nil)
		return
	}
	defer reader.Close()

	var lastUsage *schema.Usage
	defer func() {
		if lastUsage != nil {
			f.observeTokens(pool, inst, "chat_completions", lastUsage)
			recordUsage(w, lastUsage)
		}
		finish(lastUsage)
	}()

	for {
		select {
		case <-ctx.Done():
			return
		default:
		}
		chunks, done, err := reader.Next()
		if err != nil {
			var bse *schema.BackendStreamError
			if errors.As(err, &bse) {
				sse.data(errorChunk(meta, backendErrorObject(http.StatusBadGateway, bse.Body)))
			} else {
				sse.data(errorChunk(meta, errorObject(http.StatusBadGateway, "stream_error", err.Error())))
			}
			return
		}
		for _, c := range chunks {
			var probe struct {
				streamMeta
				Choices []json.RawMessage `json:"choices"`
				Usage   *schema.Usage     `json:"usage"`
			}
			if perr := json.Unmarshal(c, &probe); perr == nil {
				if probe.Usage != nil {
					lastUsage = probe.Usage
				}
				if probe.ID != "" {
					meta = probe.streamMeta
				}
			}
			if a.optedOut && len(probe.Choices) == 0 && probe.Usage != nil {
				continue
			}
			sse.data(finishChatChunk(w, c, pool, exclude))
		}
		if done {
			sse.writeRaw("data: [DONE]\n\n")
			return
		}
	}
}

// writeJSON serializes v as a JSON response body.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
