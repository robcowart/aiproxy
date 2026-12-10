package frontend

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"time"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/schema"
)

// nativeRoute is a backend route that aiproxy forwards without translation. Only pools whose schema serves the route
// are used.
type nativeRoute struct {
	name     string
	method   string
	path     string
	schemas  []config.SchemaName
	endpoint config.EndpointType
	// params merges the pool parameters into the body, as for chat requests.
	params bool
}

var (
	openAICompatible = []config.SchemaName{config.SchemaOpenAI, config.SchemaLlamaCPP, config.SchemaVLLM}

	completionsRoute = nativeRoute{name: "completions", method: http.MethodPost, path: "/v1/completions", schemas: openAICompatible, endpoint: config.EndpointChatCompletions, params: true}
	tokenizeRoute    = nativeRoute{name: "tokenize", method: http.MethodPost, path: "/tokenize", schemas: []config.SchemaName{config.SchemaLlamaCPP, config.SchemaVLLM}}
	detokenizeRoute  = nativeRoute{name: "detokenize", method: http.MethodPost, path: "/detokenize", schemas: []config.SchemaName{config.SchemaLlamaCPP, config.SchemaVLLM}}
	templateRoute    = nativeRoute{name: "apply_template", method: http.MethodPost, path: "/apply-template", schemas: []config.SchemaName{config.SchemaLlamaCPP}, endpoint: config.EndpointChatCompletions}
	propsRoute       = nativeRoute{name: "props", method: http.MethodGet, path: "/props", schemas: []config.SchemaName{config.SchemaLlamaCPP}}
)

// nativePool finds the pool for route. Without a model, the only pool that can serve the route is used, so llama.cpp
// clients that send no model still work against a single llama.cpp pool.
func (f *Frontend) nativePool(model string, route nativeRoute) (*backend.Pool, *chatFailure) {
	usable := func(p *backend.Pool) bool {
		return slices.Contains(route.schemas, p.Schema) && (route.endpoint == "" || p.Endpoint == route.endpoint)
	}
	if model == "" {
		var found *backend.Pool
		for _, p := range f.pools.All() {
			if usable(p) {
				if found != nil {
					return nil, &chatFailure{status: http.StatusBadRequest, code: "invalid_request", msg: "model is required"}
				}
				found = p
			}
		}
		if found == nil {
			return nil, &chatFailure{status: http.StatusNotImplemented, code: "unsupported_endpoint", msg: "no pool serves " + route.path}
		}
		return found, nil
	}
	p, ok := f.pools.Get(model)
	if !ok {
		return nil, &chatFailure{status: http.StatusNotFound, code: "model_not_found", msg: "unknown model: " + model}
	}
	if !slices.Contains(route.schemas, p.Schema) {
		return nil, &chatFailure{status: http.StatusNotImplemented, code: "unsupported_endpoint", msg: fmt.Sprintf("model %q uses schema %s, which does not serve %s", model, p.Schema, route.path)}
	}
	if route.endpoint != "" && p.Endpoint != route.endpoint {
		return nil, &chatFailure{status: http.StatusBadRequest, code: "wrong_endpoint", msg: fmt.Sprintf("model %q serves %s", model, p.Endpoint)}
	}
	return p, nil
}

func (f *Frontend) handleNative(route nativeRoute) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("read body: %v", err))
			return
		}
		var probe struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		if len(bytes.TrimSpace(body)) > 0 {
			if err := json.Unmarshal(body, &probe); err != nil {
				writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("parse body: %v", err))
				return
			}
		}
		pool, fl := f.nativePool(probe.Model, route)
		if fl != nil {
			fl.write(w)
			return
		}
		if route.params && len(pool.Parameters) > 0 {
			if body, err = backend.MergeBodyExtras(body, pool.Parameters); err != nil {
				writeError(w, http.StatusInternalServerError, "translate_request", err.Error())
				return
			}
			if s, ok := pool.Parameters["stream"].(bool); ok {
				probe.Stream = s
			}
		}
		inst, err := pool.Pick(sessionKey(r, pool.Model))
		if err != nil {
			writeError(w, http.StatusServiceUnavailable, "no_backend", err.Error())
			return
		}
		defer pool.Release(inst)
		noteTarget(w, pool, inst)
		if route.params {
			noteOverrides(w, pool)
		}

		breq := &schema.BackendRequest{Method: route.method, Path: route.path, Body: body}
		if probe.Stream && route.name == completionsRoute.name {
			f.streamNative(r.Context(), w, pool, inst, breq, route, streamMeta{ID: backend.RequestID(r.Context()), Object: "text_completion", Model: pool.Model})
			return
		}
		f.forwardNative(r.Context(), w, pool, inst, breq, route)
	}
}

// handleProps forwards llama-server GET /props. The model query parameter is rewritten to the id the backend uses.
func (f *Frontend) handleProps(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	pool, fl := f.nativePool(q.Get("model"), propsRoute)
	if fl != nil {
		fl.write(w)
		return
	}
	if q.Has("model") {
		q.Set("model", f.backendModelID(r.Context(), pool))
	}
	inst, err := pool.Pick(sessionKey(r, pool.Model))
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "no_backend", err.Error())
		return
	}
	defer pool.Release(inst)
	noteTarget(w, pool, inst)
	path := propsRoute.path
	if len(q) > 0 {
		path += "?" + q.Encode()
	}
	f.forwardNative(r.Context(), w, pool, inst, &schema.BackendRequest{Method: http.MethodGet, Path: path}, propsRoute)
}

// handleModel is OpenAI GET /v1/models/{model}.
func (f *Frontend) handleModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	pool, ok := f.pools.Get(id)
	if !ok {
		writeError(w, http.StatusNotFound, "model_not_found", "unknown model: "+id)
		return
	}
	writeJSON(w, http.StatusOK, f.resolveModelInfo(r.Context(), pool))
}

// forwardNative returns the backend response unchanged, except that errors get the OpenAI error shape.
func (f *Frontend) forwardNative(ctx context.Context, w http.ResponseWriter, pool *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest, route nativeRoute) {
	body, finish := f.doAndRead(ctx, pool, inst, breq, w, route.name)
	if body == nil {
		return
	}
	var probe struct {
		Usage *schema.Usage `json:"usage"`
	}
	_ = json.Unmarshal(body, &probe)
	defer finish(probe.Usage)
	f.observeTokens(pool, inst, route.name, probe.Usage)
	recordUsage(w, probe.Usage)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
}

// streamNative copies an OpenAI-shaped SSE stream event by event. Backend error events and failures end the stream
// with an error chunk, as for chat.
func (f *Frontend) streamNative(ctx context.Context, w http.ResponseWriter, pool *backend.Pool, inst *backend.Instance, breq *schema.BackendRequest, route nativeRoute, meta streamMeta) {
	sse, ok := newSSEWriter(w)
	if !ok {
		writeError(w, http.StatusInternalServerError, "no_flusher", "streaming not supported")
		return
	}
	defer sse.close()
	sse.keepalive(f.keepalive)
	fail := func(obj json.RawMessage, plain func()) {
		if !sse.beforeOpen(plain) {
			sse.data(errorChunk(meta, obj))
		}
	}

	start := time.Now()
	resp, finish, err := f.fwd.Do(ctx, pool, inst, breq)
	if err != nil {
		fail(errorObject(http.StatusBadGateway, "backend_error", err.Error()), func() {
			writeError(w, http.StatusBadGateway, "backend_error", err.Error())
		})
		return
	}
	defer resp.Body.Close()
	f.observeClient(pool, route.name, resp.StatusCode, start)
	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(resp.Body)
		fail(backendErrorObject(resp.StatusCode, body), func() { proxyError(w, resp.StatusCode, body) })
		finish(nil)
		return
	}

	var lastUsage *schema.Usage
	defer func() {
		f.observeTokens(pool, inst, route.name, lastUsage)
		recordUsage(w, lastUsage)
		finish(lastUsage)
	}()
	scanner := schema.NewSSEScanner(resp.Body)
	for {
		ev, err := scanner.Next()
		if err == io.EOF {
			return
		}
		if err != nil {
			if ctx.Err() == nil {
				sse.data(errorChunk(meta, errorObject(http.StatusBadGateway, "stream_error", err.Error())))
			}
			return
		}
		if ev == nil || len(ev.Data) == 0 {
			continue
		}
		data := bytes.TrimSpace(ev.Data)
		if bytes.Equal(data, []byte("[DONE]")) {
			sse.writeRaw("data: [DONE]\n\n")
			return
		}
		var probe struct {
			streamMeta
			Error json.RawMessage `json:"error"`
			Usage *schema.Usage   `json:"usage"`
		}
		if json.Unmarshal(data, &probe) == nil {
			if len(probe.Error) > 0 && string(probe.Error) != "null" {
				sse.data(errorChunk(meta, backendErrorObject(http.StatusBadGateway, data)))
				return
			}
			if probe.Usage != nil {
				lastUsage = probe.Usage
			}
			if probe.ID != "" {
				meta.ID, meta.Created = probe.ID, probe.Created
			}
		}
		sse.data(data)
	}
}
