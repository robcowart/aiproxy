package reqlog

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeCluster records requests and answers from a table keyed by "METHOD path".
type fakeCluster struct {
	mu       sync.Mutex
	requests []string
	bodies   map[string]string
	answers  map[string]func(w http.ResponseWriter, r *http.Request, body string)
}

func newFakeCluster(t *testing.T) (*fakeCluster, *httptest.Server) {
	fc := &fakeCluster{bodies: map[string]string{}, answers: map[string]func(http.ResponseWriter, *http.Request, string){}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var rd io.Reader = r.Body
		if r.Header.Get("Content-Encoding") == "gzip" {
			gz, err := gzip.NewReader(r.Body)
			require.NoError(t, err)
			rd = gz
		}
		b, _ := io.ReadAll(rd)
		key := r.Method + " " + r.URL.Path
		fc.mu.Lock()
		fc.requests = append(fc.requests, r.Method+" "+r.URL.RequestURI())
		fc.bodies[key] = string(b)
		answer := fc.answers[key]
		fc.mu.Unlock()
		w.Header().Set("X-Elastic-Product", "Elasticsearch")
		w.Header().Set("Content-Type", "application/json")
		if answer == nil {
			if key == "GET /" {
				_, _ = io.WriteString(w, `{"version":{"number":"9.2.0","distribution":"opensearch"},"tagline":"You Know, for Search"}`)
				return
			}
			w.WriteHeader(http.StatusNotFound)
			_, _ = io.WriteString(w, `{"error":"not found"}`)
			return
		}
		answer(w, r, string(b))
	}))
	t.Cleanup(srv.Close)
	return fc, srv
}

func (fc *fakeCluster) on(key string, fn func(w http.ResponseWriter, r *http.Request, body string)) {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	fc.answers[key] = fn
}

func (fc *fakeCluster) seen() []string {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	return append([]string(nil), fc.requests...)
}

func reply(status int, body string) func(http.ResponseWriter, *http.Request, string) {
	return func(w http.ResponseWriter, _ *http.Request, _ string) {
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

func clientStore(t *testing.T, output, url string) *httpStore {
	t.Helper()
	st, err := newStore(context.Background(), config.RequestLogConfig{Output: output, Addresses: []string{url}}, false)
	require.NoError(t, err)
	return st
}

func TestHTTPStoreBulkAndSearch(t *testing.T) {
	for _, output := range []string{"elasticsearch", "opensearch"} {
		t.Run(output, func(t *testing.T) {
			fc, srv := newFakeCluster(t)
			st := clientStore(t, output, srv.URL)
			ctx := context.Background()
			require.NoError(t, st.Ping(ctx))

			fc.on("POST /_bulk", reply(200, `{"items":[{"create":{"status":201}},{"create":{"status":409,"error":{"type":"version_conflict_engine_exception","reason":"exists"}}}]}`))
			res, err := st.Bulk(ctx, []bulkOp{{Index: "a", ID: "1", Body: []byte(`{"x":1}`)}, {Index: "a", ID: "2", Body: []byte(`{"x":2}`)}})
			require.NoError(t, err)
			assert.Equal(t, []bulkResult{{Status: 201}, {Status: 409, Type: "version_conflict_engine_exception", Reason: "exists"}}, res)
			fc.mu.Lock()
			assert.Equal(t, "{\"create\":{\"_id\":\"1\",\"_index\":\"a\"}}\n{\"x\":1}\n{\"create\":{\"_id\":\"2\",\"_index\":\"a\"}}\n{\"x\":2}\n", fc.bodies["POST /_bulk"])
			fc.mu.Unlock()

			fc.on("POST /aiproxy-requests-chunks/_search", reply(200, `{"hits":{"hits":[{"_id":"c1","_source":{"chunk":{"seq":1}},"sort":["request.x",1]}]}}`))
			hits, err := st.Search(ctx, query{Index: "aiproxy-requests-chunks", Terms: map[string]string{"event.id": "e"}, Sort: []string{"chunk.path", "chunk.seq"}, Size: 16, SearchAfter: []any{"a", json.Number("3")}, SourceExcludes: []string{"raw"}})
			require.NoError(t, err)
			require.Len(t, hits, 1)
			assert.Equal(t, []any{"request.x", json.Number("1")}, hits[0].Sort)
			fc.mu.Lock()
			assert.JSONEq(t, `{"size":16,"track_total_hits":false,"query":{"bool":{"filter":[{"term":{"event.id":"e"}}],"must_not":null}},
				"sort":[{"chunk.path":"asc"},{"chunk.seq":"asc"}],"search_after":["a",3],"_source":{"excludes":["raw"]}}`, fc.bodies["POST /aiproxy-requests-chunks/_search"])
			fc.mu.Unlock()
			assert.Contains(t, fc.seen(), "POST /aiproxy-requests-chunks/_search?ignore_unavailable=true")
		})
	}
}

func TestHTTPStoreTemplateOverwrite(t *testing.T) {
	fc, srv := newFakeCluster(t)
	st := clientStore(t, "elasticsearch", srv.URL)
	ctx := context.Background()
	body := []byte(`{"version":2,"index_patterns":["x"]}`)

	fc.on("GET /_index_template/x", reply(200, `{"index_templates":[{"name":"x","index_template":{"version":2}}]}`))
	fc.on("PUT /_index_template/x", reply(200, `{"acknowledged":true}`))
	require.NoError(t, st.EnsureTemplate(ctx, "x", body, OverwriteIfNewer))
	assert.NotContains(t, fc.seen(), "PUT /_index_template/x")

	fc.on("GET /_index_template/x", reply(200, `{"index_templates":[{"name":"x","index_template":{"version":1}}]}`))
	require.NoError(t, st.EnsureTemplate(ctx, "x", body, OverwriteIfNewer))
	assert.Contains(t, fc.seen(), "PUT /_index_template/x")

	fc.on("PUT /_index_template/x", reply(400, `{"error":{"type":"illegal_argument_exception","reason":"index template [x] already exists"}}`))
	require.NoError(t, st.EnsureTemplate(ctx, "x", body, OverwriteNever))
	assert.Contains(t, fc.seen(), "PUT /_index_template/x?create=true")
	assert.Error(t, st.EnsureTemplate(ctx, "x", body, OverwriteAlways))
}

func TestHTTPStorePolicies(t *testing.T) {
	ctx := context.Background()

	fc, srv := newFakeCluster(t)
	es := clientStore(t, "elasticsearch", srv.URL)
	fc.on("GET /_ilm/policy/p", reply(200, `{"p":{"version":4,"policy":{"_meta":{"aiproxy_version":1}}}}`))
	fc.on("PUT /_ilm/policy/p", reply(200, `{"acknowledged":true}`))
	require.NoError(t, es.EnsurePolicy(ctx, "p", []byte(`{"policy":{"_meta":{"aiproxy_version":1}}}`), OverwriteIfNewer))
	assert.NotContains(t, fc.seen(), "PUT /_ilm/policy/p")
	require.NoError(t, es.EnsurePolicy(ctx, "p", []byte(`{"policy":{"_meta":{"aiproxy_version":2}}}`), OverwriteIfNewer))
	assert.Contains(t, fc.seen(), "PUT /_ilm/policy/p")

	fc, srv = newFakeCluster(t)
	os := clientStore(t, "opensearch", srv.URL)
	fc.on("GET /_plugins/_ism/policies/p", reply(200, `{"_id":"p","_seq_no":7,"_primary_term":2,"policy":{"description":"aiproxy request log (aiproxy_version 1)"}}`))
	fc.on("PUT /_plugins/_ism/policies/p", reply(200, `{"_id":"p"}`))
	require.NoError(t, os.EnsurePolicy(ctx, "p", []byte(`{"policy":{"description":"aiproxy request log (aiproxy_version 2)"}}`), OverwriteIfNewer))
	assert.Contains(t, fc.seen(), "PUT /_plugins/_ism/policies/p?if_seq_no=7&if_primary_term=2")

	fc, srv = newFakeCluster(t)
	os = clientStore(t, "opensearch", srv.URL)
	fc.on("PUT /_plugins/_ism/policies/p", reply(201, `{"_id":"p"}`))
	require.NoError(t, os.EnsurePolicy(ctx, "p", []byte(`{"policy":{}}`), OverwriteNever))
	assert.Contains(t, fc.seen(), "PUT /_plugins/_ism/policies/p")
}

func TestNewSinkSetupInstallsTemplatesAndPolicy(t *testing.T) {
	fc, srv := newFakeCluster(t)
	for _, k := range []string{"PUT /_ilm/policy/aiproxy-requests", "PUT /_index_template/aiproxy-requests", "PUT /_index_template/aiproxy-requests-chunks"} {
		fc.on(k, reply(200, `{"acknowledged":true}`))
	}
	cfg := testSinkConfig()
	cfg.Addresses = []string{srv.URL}
	cfg.Template.Overwrite, cfg.Policy.Overwrite = "if_newer", "if_newer"
	cfg.Policy.Name, cfg.Policy.RetentionDays = "aiproxy-requests", 30
	s, err := New(context.Background(), cfg, nil, nil)
	require.NoError(t, err)
	require.NoError(t, s.setup(context.Background()))
	fc.mu.Lock()
	defer fc.mu.Unlock()
	assert.Contains(t, fc.bodies["PUT /_index_template/aiproxy-requests"], `"index.lifecycle.name": "aiproxy-requests"`)
	assert.True(t, strings.Contains(fc.bodies["PUT /_ilm/policy/aiproxy-requests"], `"min_age": "30d"`))
}
