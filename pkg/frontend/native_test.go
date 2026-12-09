package frontend

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/logging"
	"github.com/robcowart/aiproxy/pkg/schema"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type testPool struct {
	model    string
	schema   config.SchemaName
	endpoint config.EndpointType
	params   map[string]any
	handler  http.HandlerFunc
}

func newFrontend(t *testing.T, pools ...testPool) *Frontend {
	t.Helper()
	cfg := &config.Config{Server: config.ServerConfig{Host: "127.0.0.1", Port: 8080, APIKey: "clientkey", StreamKeepalive: -1}}
	for _, p := range pools {
		srv := httptest.NewServer(p.handler)
		t.Cleanup(srv.Close)
		if p.endpoint == "" {
			p.endpoint = config.EndpointChatCompletions
		}
		cfg.Pools = append(cfg.Pools, config.PoolConfig{
			Model: p.model, Endpoint: p.endpoint, Schema: p.schema, Parameters: p.params,
			SessionTimeout: 60, HealthCheckInterval: 30,
			Instances: []config.InstanceConfig{{URL: srv.URL, APIKey: "beK"}},
		})
	}
	require.NoError(t, cfg.Validate())
	reg, err := backend.NewRegistry(cfg, schema.NewRegistry())
	require.NoError(t, err)
	return NewFrontend(cfg, reg, backend.NewForwarder(logging.NewNop(), nil), logging.NewNop(), nil)
}

func getPath(h http.Handler, path string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, path, nil)
	req.Header.Set("Authorization", "Bearer clientkey")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func chatOK(content string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"` + content + `","reasoning_content":"thought"},"finish_reason":"stop"}]}`))
	}
}

func TestChat_ModelsFallback(t *testing.T) {
	var sentModels []string
	down := func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"message":"loading"}}`))
	}
	second := func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		sentModels = append(sentModels, body["model"].(string))
		assert.NotContains(t, body, "models")
		chatOK("from b")(w, r)
	}
	f := newFrontend(t,
		testPool{model: "a", schema: config.SchemaVLLM, handler: down},
		testPool{model: "b", schema: config.SchemaVLLM, handler: second},
	)

	w := postChat(f.Handler(), "/v1/chat/completions", `{"model":"a","models":["missing","b"],"messages":[{"role":"user","content":"hi"}]}`)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "from b")
	assert.Equal(t, []string{"b"}, sentModels)

	w = postChat(f.Handler(), "/v1/chat/completions", `{"models":["a"],"messages":[{"role":"user","content":"hi"}]}`)
	assert.Equal(t, http.StatusServiceUnavailable, w.Code)
	assert.Contains(t, w.Body.String(), `"message":"loading"`)

	w = postChat(f.Handler(), "/v1/chat/completions", `{"model":"a","models":["b"],"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	assert.Equal(t, http.StatusOK, w.Code)
}

func TestChat_ProviderAndExclude(t *testing.T) {
	f := newFrontend(t, testPool{model: "a", schema: config.SchemaLlamaCPP, handler: func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body["stream"] == true {
			_, _ = w.Write([]byte(`data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"thought"}}]}` + "\n\ndata: [DONE]\n\n"))
			return
		}
		chatOK("hi")(w, r)
	}})

	w := postChat(f.Handler(), "/v1/chat/completions", `{"model":"a","messages":[{"role":"user","content":"hi"}]}`)
	assert.Contains(t, w.Body.String(), `"provider":"llamacpp"`)
	assert.Contains(t, w.Body.String(), `"reasoning_content":"thought"`)

	w = postChat(f.Handler(), "/v1/chat/completions", `{"model":"a","reasoning":{"exclude":true},"messages":[{"role":"user","content":"hi"}]}`)
	assert.NotContains(t, w.Body.String(), "thought")

	w = postChat(f.Handler(), "/v1/chat/completions", `{"model":"a","stream":true,"reasoning":{"exclude":true},"messages":[{"role":"user","content":"hi"}]}`)
	assert.Contains(t, w.Body.String(), `"provider":"llamacpp"`)
	assert.NotContains(t, w.Body.String(), "thought")
}

func TestModelByID(t *testing.T) {
	f := newFrontend(t, testPool{model: "org/model-1", schema: config.SchemaLlamaCPP, handler: func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}})
	for _, p := range []string{"/v1/models/org/model-1", "/api/v1/models/org/model-1", "/models/org/model-1"} {
		w := getPath(f.Handler(), p)
		assert.Equal(t, http.StatusOK, w.Code, p)
		assert.Contains(t, w.Body.String(), `"id":"org/model-1"`)
	}
	assert.Equal(t, http.StatusNotFound, getPath(f.Handler(), "/v1/models/nope").Code)
}

func TestCompletions(t *testing.T) {
	var sent map[string]any
	f := newFrontend(t,
		testPool{model: "a", schema: config.SchemaVLLM, params: map[string]any{"top_k": 5}, handler: func(w http.ResponseWriter, r *http.Request) {
			assert.Equal(t, "/v1/completions", r.URL.Path)
			_ = json.NewDecoder(r.Body).Decode(&sent)
			if sent["stream"] == true {
				_, _ = w.Write([]byte(`data: {"id":"cmpl-1","object":"text_completion","created":3,"model":"a","choices":[{"index":0,"text":"lo","logprobs":null}]}` + "\n\n"))
				_, _ = w.Write([]byte(`data: {"error":{"message":"boom"}}` + "\n\n"))
				return
			}
			_, _ = w.Write([]byte(`{"id":"cmpl-1","object":"text_completion","choices":[{"index":0,"text":"lo"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
		}},
		testPool{model: "c", schema: config.SchemaAnthropic, handler: func(http.ResponseWriter, *http.Request) {}},
	)

	w := postChat(f.Handler(), "/v1/completions", `{"model":"a","prompt":"hel","min_p":0.1}`)
	require.Equal(t, http.StatusOK, w.Code)
	assert.JSONEq(t, `{"id":"cmpl-1","object":"text_completion","choices":[{"index":0,"text":"lo"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`, w.Body.String())
	assert.EqualValues(t, 5, sent["top_k"])
	assert.EqualValues(t, 0.1, sent["min_p"])

	w = postChat(f.Handler(), "/api/v1/completions", `{"model":"a","prompt":"hel","stream":true}`)
	assert.Contains(t, w.Body.String(), `"text":"lo"`)
	last := lastData(t, w.Body.String())
	assert.Equal(t, "text_completion", last["object"])
	assert.Equal(t, "cmpl-1", last["id"])
	assert.Equal(t, "error", last["choices"].([]any)[0].(map[string]any)["finish_reason"])

	assert.Equal(t, http.StatusNotImplemented, postChat(f.Handler(), "/v1/completions", `{"model":"c","prompt":"x"}`).Code)
}

func TestTokenizeAndTemplate(t *testing.T) {
	var paths []string
	llama := func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		b, _ := io.ReadAll(r.Body)
		_, _ = w.Write([]byte(`{"echo":` + string(b) + `}`))
	}
	f := newFrontend(t,
		testPool{model: "l", schema: config.SchemaLlamaCPP, handler: llama},
		testPool{model: "v", schema: config.SchemaVLLM, handler: llama},
		testPool{model: "e", schema: config.SchemaLlamaCPP, endpoint: config.EndpointEmbeddings, handler: llama},
	)
	h := f.Handler()

	w := postChat(h, "/tokenize", `{"model":"v","prompt":"hi"}`)
	assert.JSONEq(t, `{"echo":{"model":"v","prompt":"hi"}}`, w.Body.String())
	assert.Equal(t, http.StatusOK, postChat(h, "/detokenize", `{"model":"e","tokens":[1]}`).Code)
	assert.Equal(t, http.StatusBadRequest, postChat(h, "/tokenize", `{"content":"hi"}`).Code)

	w = postChat(h, "/apply-template", `{"messages":[{"role":"user","content":"hi"}]}`)
	assert.Equal(t, http.StatusOK, w.Code, "the only llama.cpp chat pool is used")
	assert.Equal(t, http.StatusNotImplemented, postChat(h, "/apply-template", `{"model":"v","messages":[]}`).Code)
	assert.Equal(t, []string{"/tokenize", "/detokenize", "/apply-template"}, paths)
}

func TestProps(t *testing.T) {
	var query string
	f := newFrontend(t, testPool{model: "l", schema: config.SchemaLlamaCPP, handler: func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"l-Q4_K_M.gguf","aliases":["l"]}]}`))
		case "/props":
			if !strings.Contains(r.URL.RawQuery, "autoload=false&model=") || strings.Contains(r.URL.RawQuery, "x=1") {
				query = r.URL.RawQuery
			}
			_, _ = w.Write([]byte(`{"default_generation_settings":{"n_ctx":4096},"build_info":"b1"}`))
		}
	}})
	w := getPath(f.Handler(), "/props?model=l&x=1")
	require.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), `"build_info":"b1"`)
	assert.Equal(t, "model=l-Q4_K_M.gguf&x=1", query)

	assert.Equal(t, http.StatusOK, getPath(f.Handler(), "/props").Code)
}
