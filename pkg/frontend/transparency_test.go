package frontend

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/logging"
	"github.com/robcowart/aiproxy/pkg/schema"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newChatFrontend(t *testing.T, sch config.SchemaName, chatH http.HandlerFunc) *Frontend {
	t.Helper()
	srv := httptest.NewServer(chatH)
	t.Cleanup(srv.Close)
	cfg := &config.Config{
		Server: config.ServerConfig{Host: "127.0.0.1", Port: 8080, APIKey: "clientkey", StreamKeepalive: -1},
		Pools: []config.PoolConfig{{
			Model: "chat-model", Endpoint: config.EndpointChatCompletions, Schema: sch,
			SessionTimeout: 60, HealthCheckInterval: 30,
			Instances: []config.InstanceConfig{{URL: srv.URL, APIKey: "beK"}},
		}},
	}
	require.NoError(t, cfg.Validate())
	reg, err := backend.NewRegistry(cfg, schema.NewRegistry())
	require.NoError(t, err)
	return NewFrontend(cfg, reg, backend.NewForwarder(logging.NewNop(), nil), logging.NewNop(), nil)
}

func postChat(h http.Handler, path, body string, hdr ...string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer clientkey")
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func lastData(t *testing.T, body string) map[string]any {
	t.Helper()
	var last string
	for _, line := range strings.Split(body, "\n") {
		if d, ok := strings.CutPrefix(line, "data: "); ok {
			last = d
		}
	}
	var out map[string]any
	require.NoError(t, json.Unmarshal([]byte(last), &out), "last data line: %q", last)
	return out
}

func TestChat_UnknownFieldsPassThrough(t *testing.T) {
	for _, sch := range []config.SchemaName{config.SchemaLlamaCPP, config.SchemaVLLM, config.SchemaOpenAI} {
		t.Run(string(sch), func(t *testing.T) {
			var sent map[string]any
			f := newChatFrontend(t, sch, func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				require.NoError(t, json.Unmarshal(b, &sent))
				_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","provider":"local",` +
					`"choices":[{"index":0,"message":{"role":"assistant","content":"hi","refusal":null,"annotations":[]},"finish_reason":"stop","stop_reason":null}],` +
					`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"cost":0.5}}`))
			})
			w := postChat(f.Handler(), "/v1/chat/completions", `{"model":"chat-model","top_k":40,"min_p":0.05,"samplers":["top_k","min_p"],`+
				`"logit_bias":{"1":-100},"transforms":["middle-out"],"messages":[{"role":"user","content":"hi","cache_control":{"type":"ephemeral"}}]}`)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())

			assert.EqualValues(t, 40, sent["top_k"])
			assert.EqualValues(t, 0.05, sent["min_p"])
			assert.Equal(t, []any{"top_k", "min_p"}, sent["samplers"])
			assert.Equal(t, map[string]any{"1": float64(-100)}, sent["logit_bias"])
			assert.Equal(t, []any{"middle-out"}, sent["transforms"])
			msg := sent["messages"].([]any)[0].(map[string]any)
			assert.Equal(t, map[string]any{"type": "ephemeral"}, msg["cache_control"])

			var got map[string]any
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &got))
			assert.Equal(t, "local", got["provider"])
			choice := got["choices"].([]any)[0].(map[string]any)
			assert.Contains(t, choice, "stop_reason")
			assert.Equal(t, []any{}, choice["message"].(map[string]any)["annotations"])
			assert.EqualValues(t, 0.5, got["usage"].(map[string]any)["cost"])
		})
	}
}

func TestChat_UnknownStreamFieldsPassThrough(t *testing.T) {
	f := newChatFrontend(t, config.SchemaLlamaCPP, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","prompt_progress":{"total":5},"choices":[{"index":0,"delta":{"content":"hi"},"logprobs":null}]}` + "\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	w := postChat(f.Handler(), "/v1/chat/completions", `{"model":"chat-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	assert.Contains(t, w.Body.String(), `"prompt_progress":{"total":5}`)
}

func TestErrors_OpenAIShape(t *testing.T) {
	f := newChatFrontend(t, config.SchemaVLLM, func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		w.WriteHeader(http.StatusBadRequest)
		if bytes.Contains(b, []byte("plain")) {
			_, _ = w.Write([]byte("bad things"))
			return
		}
		_, _ = w.Write([]byte(`{"object":"error","message":"too long","type":"BadRequestError","param":null,"code":400}`))
	})
	h := f.Handler()

	w := postChat(h, "/v1/chat/completions", `{"model":"nope","messages":[]}`)
	assert.Equal(t, http.StatusNotFound, w.Code)
	assert.JSONEq(t, `{"error":{"message":"unknown model: nope","type":"not_found_error","param":null,"code":"model_not_found"}}`, w.Body.String())

	w = postChat(h, "/v1/chat/completions", `{"model":"chat-model","messages":[{"role":"user","content":"hi"}]}`)
	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.JSONEq(t, `{"error":{"message":"too long","type":"BadRequestError","param":null,"code":400}}`, w.Body.String())

	w = postChat(h, "/v1/chat/completions", `{"model":"chat-model","messages":[{"role":"user","content":"plain"}]}`)
	assert.JSONEq(t, `{"error":{"message":"bad things","type":"invalid_request_error","param":null,"code":null}}`, w.Body.String())

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	assert.JSONEq(t, `{"error":{"message":"missing bearer token","type":"authentication_error","param":null,"code":"invalid_api_key"}}`, rec.Body.String())
}

func TestBackendErrorObject(t *testing.T) {
	cases := map[string]string{
		`{"error":{"code":400,"message":"ctx","type":"exceed_context_size_error","n_ctx":8}}`: `{"code":400,"message":"ctx","type":"exceed_context_size_error","n_ctx":8,"param":null}`,
		`{"error":"oops"}`:           `{"message":"oops","type":"server_error","param":null,"code":null}`,
		`{"detail":"Not Found"}`:     `{"message":"Not Found","type":"server_error","param":null,"code":null}`,
		`{"detail":[{"loc":["x"]}]}`: `{"message":"[{\"loc\":[\"x\"]}]","type":"server_error","param":null,"code":null}`,
	}
	for in, want := range cases {
		assert.JSONEq(t, want, string(backendErrorObject(http.StatusBadGateway, []byte(in))), in)
	}
}

func TestChat_StreamErrorChunk(t *testing.T) {
	f := newChatFrontend(t, config.SchemaLlamaCPP, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`data: {"id":"c1","object":"chat.completion.chunk","created":7,"model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n"))
		_, _ = w.Write([]byte(`data: {"error":{"code":500,"message":"boom","type":"server_error"}}` + "\n\n"))
	})
	w := postChat(f.Handler(), "/v1/chat/completions", `{"model":"chat-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	assert.NotContains(t, w.Body.String(), "[DONE]")
	last := lastData(t, w.Body.String())
	assert.Equal(t, "c1", last["id"])
	assert.EqualValues(t, 7, last["created"])
	assert.Equal(t, "boom", last["error"].(map[string]any)["message"])
	assert.Equal(t, "error", last["choices"].([]any)[0].(map[string]any)["finish_reason"])
}

func TestChat_StreamKeepalive(t *testing.T) {
	slow := func(status int) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			time.Sleep(150 * time.Millisecond)
			w.WriteHeader(status)
			if status >= 400 {
				_, _ = w.Write([]byte(`{"error":{"message":"overloaded","type":"server_error"}}`))
				return
			}
			_, _ = w.Write([]byte(`data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\ndata: [DONE]\n\n"))
		}
	}
	body := `{"model":"chat-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`

	f := newChatFrontend(t, config.SchemaLlamaCPP, slow(http.StatusOK))
	f.keepalive = 30 * time.Millisecond
	w := postChat(f.Handler(), "/v1/chat/completions", body)
	assert.Equal(t, http.StatusOK, w.Code)
	assert.True(t, strings.HasPrefix(w.Body.String(), ": keepalive\n\n"), w.Body.String())
	assert.Contains(t, w.Body.String(), "data: [DONE]")

	f = newChatFrontend(t, config.SchemaLlamaCPP, slow(http.StatusServiceUnavailable))
	f.keepalive = 30 * time.Millisecond
	w = postChat(f.Handler(), "/v1/chat/completions", body)
	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "overloaded", lastData(t, w.Body.String())["error"].(map[string]any)["message"])

	f = newChatFrontend(t, config.SchemaLlamaCPP, slow(http.StatusServiceUnavailable))
	f.keepalive = time.Second
	w = postChat(f.Handler(), "/v1/chat/completions", body)
	assert.Equal(t, http.StatusServiceUnavailable, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
}

func TestRequestID(t *testing.T) {
	var seen string
	f := newChatFrontend(t, config.SchemaLlamaCPP, func(w http.ResponseWriter, r *http.Request) {
		seen = r.Header.Get("X-Request-Id")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[]}`))
	})
	body := `{"model":"chat-model","messages":[{"role":"user","content":"hi"}]}`

	w := postChat(f.Handler(), "/v1/chat/completions", body, "X-Request-Id", "abc-123")
	assert.Equal(t, "abc-123", w.Header().Get("X-Request-Id"))
	assert.Equal(t, "abc-123", seen)

	w = postChat(f.Handler(), "/v1/chat/completions", body)
	assert.Regexp(t, `^req-[0-9a-f]{32}$`, w.Header().Get("X-Request-Id"))
	assert.Equal(t, w.Header().Get("X-Request-Id"), seen)
}

func TestPathAliases(t *testing.T) {
	f := newChatFrontend(t, config.SchemaLlamaCPP, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[]}`))
	})
	body := `{"model":"chat-model","messages":[{"role":"user","content":"hi"}]}`
	for _, p := range []string{"/v1/chat/completions", "/api/v1/chat/completions", "/chat/completions"} {
		assert.Equal(t, http.StatusOK, postChat(f.Handler(), p, body).Code, p)
	}
	for _, p := range []string{"/v1/models", "/api/v1/models", "/models"} {
		req := httptest.NewRequest(http.MethodGet, p, nil)
		req.Header.Set("Authorization", "Bearer clientkey")
		w := httptest.NewRecorder()
		f.Handler().ServeHTTP(w, req)
		assert.Equal(t, http.StatusOK, w.Code, p)
	}
}
