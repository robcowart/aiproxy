package frontend

import (
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync"
	"testing"

	"github.com/robcowart/aiproxy/pkg/reqlog"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fakeRequestLog struct {
	mu      sync.Mutex
	routes  map[string]bool
	bodies  bool
	entries []*reqlog.Entry
}

func (l *fakeRequestLog) Wants(route string) bool { return l.routes[route] }
func (l *fakeRequestLog) Bodies() bool            { return l.bodies }
func (l *fakeRequestLog) Log(e *reqlog.Entry) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.entries = append(l.entries, e)
}

func (l *fakeRequestLog) only(t *testing.T) *reqlog.Entry {
	t.Helper()
	l.mu.Lock()
	defer l.mu.Unlock()
	require.Len(t, l.entries, 1)
	return l.entries[0]
}

func reasoningStreamHandler(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, d := range []string{
		`{"id":"1","object":"chat.completion.chunk","created":1,"model":"chat-model","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"let me "}}]}`,
		`{"id":"1","object":"chat.completion.chunk","created":1,"model":"chat-model","choices":[{"index":0,"delta":{"reasoning_content":"think","content":"hi"}}]}`,
		`{"id":"1","object":"chat.completion.chunk","created":1,"model":"chat-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`,
	} {
		_, _ = w.Write([]byte("data: " + d + "\n\n"))
	}
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
}

func TestRequestLog_ChatStreamEntry(t *testing.T) {
	fe := newChatFrontend(t, "llamacpp", reasoningStreamHandler)
	rl := &fakeRequestLog{routes: map[string]bool{"chat_completions": true}, bodies: true}
	fe.SetRequestLog(rl)

	body := `{"model":"missing-model","models":["chat-model"],"stream":true,"reasoning":{"exclude":true},"messages":[{"role":"user","content":"hello"}]}`
	w := postChat(fe.Handler(), "/v1/chat/completions", body, "X-Session-Id", "s1", "User-Agent", "test-agent")
	require.Equal(t, http.StatusOK, w.Code)
	assert.NotContains(t, w.Body.String(), "think")

	e := rl.only(t)
	assert.Equal(t, "chat_completions", e.Route)
	assert.Equal(t, "chat-model", e.Pool)
	assert.Equal(t, "llamacpp", e.Schema)
	assert.NotEmpty(t, e.Instance)
	assert.True(t, e.Stream)
	assert.Equal(t, http.StatusOK, e.Status)
	assert.Equal(t, "s1", e.SessionID)
	assert.Equal(t, "test-agent", e.UserAgent)
	assert.Equal(t, "192.0.2.1", e.ClientIP)
	assert.Equal(t, 1234, e.ClientPort)
	assert.Equal(t, body, string(e.RequestBody))
	assert.Equal(t, int64(len(body)), e.RequestBytes)
	assert.Equal(t, w.Body.String(), string(e.ResponseBody))
	assert.Equal(t, map[int]string{0: "let me think"}, e.ExcludedReasoning)
	require.NotNil(t, e.Usage)
	assert.Equal(t, 10, e.Usage.TotalTokens)
	require.Len(t, e.Attempts, 2)
	assert.Equal(t, reqlog.Attempt{Model: "missing-model", Status: http.StatusNotFound, Error: "model_not_found"}, e.Attempts[0])
	assert.Equal(t, "chat-model", e.Attempts[1].Model)
	assert.Equal(t, http.StatusOK, e.Attempts[1].Status)
	assert.False(t, e.FirstByte.IsZero())
	assert.Len(t, e.EventID, 36)
}

func TestRequestLog_MetadataOnlyAndRouteFilter(t *testing.T) {
	fe := newChatFrontend(t, "llamacpp", reasoningStreamHandler)
	rl := &fakeRequestLog{routes: map[string]bool{"chat_completions": true}}
	fe.SetRequestLog(rl)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer clientkey")
	fe.Handler().ServeHTTP(httptest.NewRecorder(), req)
	fe.ObserveHandler().ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/health", nil))
	assert.Empty(t, rl.entries)

	body := `{"model":"chat-model","stream":true,"messages":[{"role":"user","content":"hello"}]}`
	postChat(fe.Handler(), "/api/v1/chat/completions", body)
	e := rl.only(t)
	assert.False(t, e.Bodies)
	assert.Nil(t, e.RequestBody)
	assert.Nil(t, e.ResponseBody)
	assert.Equal(t, int64(len(body)), e.RequestBytes)
	assert.Positive(t, e.ResponseBytes)
}

func TestRequestLog_UnauthorizedIsLogged(t *testing.T) {
	fe := newChatFrontend(t, "llamacpp", reasoningStreamHandler)
	rl := &fakeRequestLog{routes: map[string]bool{"chat_completions": true}, bodies: true}
	fe.SetRequestLog(rl)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"chat-model"}`))
	fe.Handler().ServeHTTP(httptest.NewRecorder(), req)
	e := rl.only(t)
	assert.Equal(t, http.StatusUnauthorized, e.Status)
	assert.Empty(t, e.RequestBody)
	assert.Empty(t, e.Pool)
}

func TestRouteName(t *testing.T) {
	for path, want := range map[string]string{
		"/v1/chat/completions":     "chat_completions",
		"/api/v1/chat/completions": "chat_completions",
		"/chat/completions":        "chat_completions",
		"/v1/completions":          "completions",
		"/completions":             "other",
		"/embeddings":              "embeddings",
		"/v1/reranking":            "rerank",
		"/v1/models/a/b":           "models",
		"/infill":                  "infill",
		"/apply-template":          "apply_template",
		"/props":                   "props",
		"/nope":                    "other",
	} {
		assert.Equal(t, want, routeName(path), path)
	}
}

func TestClientAddrTrustedProxies(t *testing.T) {
	fe := &Frontend{trustedProxies: []netip.Prefix{netip.MustParsePrefix("10.0.0.0/8"), netip.MustParsePrefix("::1/128")}}
	req := func(remote string, xff ...string) *http.Request {
		r := httptest.NewRequest(http.MethodGet, "/", nil)
		r.RemoteAddr = remote
		for _, v := range xff {
			r.Header.Add("X-Forwarded-For", v)
		}
		return r
	}
	type addr struct {
		ip   string
		port int
		src  string
	}
	get := func(r *http.Request) addr {
		ip, port, src, _ := fe.clientAddr(r)
		return addr{ip, port, src}
	}
	assert.Equal(t, addr{"203.0.113.9", 5000, "203.0.113.9"}, get(req("203.0.113.9:5000", "198.51.100.1")))
	assert.Equal(t, addr{"198.51.100.1", 0, "10.1.2.3"}, get(req("10.1.2.3:5000", "198.51.100.1")))
	assert.Equal(t, addr{"198.51.100.7", 0, "10.1.2.3"}, get(req("10.1.2.3:5000", "6.6.6.6, 198.51.100.7", "10.9.9.9")))
	assert.Equal(t, addr{"10.0.0.1", 0, "::1"}, get(req("[::1]:5000", "10.0.0.1")))
	assert.Equal(t, addr{"10.1.2.3", 5000, "10.1.2.3"}, get(req("10.1.2.3:5000")))
}
