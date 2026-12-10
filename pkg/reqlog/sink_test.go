package reqlog

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/robcowart/aiproxy/pkg/config"
	"github.com/robcowart/aiproxy/pkg/metrics"
	"github.com/robcowart/aiproxy/pkg/schema"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testSinkConfig() config.RequestLogConfig {
	return config.RequestLogConfig{
		Enabled:           true,
		Output:            "elasticsearch",
		Index:             "aiproxy-requests",
		Bodies:            "full",
		Media:             "keep",
		Routes:            []string{"chat_completions", "embeddings"},
		MainDocumentBytes: 64 << 10,
		TextChunkBytes:    16 << 10,
		RawChunkBytes:     8 << 10,
		QueueBytes:        64 << 20,
		Bulk:              config.BulkConfig{FlushBytes: 256 << 10, FlushInterval: 1},
	}
}

func newTestSink(t *testing.T, st *memStore, cfg config.RequestLogConfig, setup func(context.Context) error) (*Sink, *metrics.Metrics) {
	t.Helper()
	if setup == nil {
		setup = func(context.Context) error { return nil }
	}
	m := metrics.New()
	s := newSink(st, st, setup, cfg, nil, m)
	return s, m
}

func chatEntry(t *testing.T, start time.Time, content string) *Entry {
	t.Helper()
	req, _ := json.Marshal(map[string]any{"model": "qwen", "stream": true, "messages": []any{map[string]any{"role": "user", "content": content}}})
	return &Entry{
		EventID:           NewEventID(start),
		Start:             start,
		End:               start.Add(1500 * time.Millisecond),
		FirstByte:         start.Add(200 * time.Millisecond),
		RequestID:         "req-1",
		Method:            http.MethodPost,
		Path:              "/v1/chat/completions",
		ClientIP:          "192.0.2.50",
		ClientPort:        53122,
		SourceIP:          "192.0.2.50",
		SourcePort:        53122,
		Route:             "chat_completions",
		Model:             "qwen",
		Pool:              "qwen",
		Schema:            "llamacpp",
		Instance:          "http://192.0.2.11:8080",
		Stream:            true,
		Status:            200,
		ResponseType:      "text/event-stream",
		Usage:             &schema.Usage{PromptTokens: 3, CompletionTokens: 2, TotalTokens: 5},
		Attempts:          []Attempt{{Model: "qwen", Pool: "qwen", Instance: "http://192.0.2.11:8080", Status: 200}},
		Overrides:         map[string]any{"temperature": 0.2},
		ExcludedReasoning: map[int]string{0: "hidden thoughts"},
		Bodies:            true,
		RequestBody:       req,
		ResponseBody: sse(
			`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}`,
			`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`[DONE]`,
		),
	}
}

func TestSinkWritesAndReaderRebuilds(t *testing.T) {
	st := newMemStore()
	s, m := newTestSink(t, st, testSinkConfig(), nil)
	s.Start()
	start := time.Date(2026, 12, 10, 9, 0, 0, 0, time.UTC)
	big := words(200 << 10)
	e := chatEntry(t, start, big)
	s.Log(e)
	require.NoError(t, s.Close(context.Background()))

	assert.Equal(t, 1, st.count("aiproxy-requests"))
	assert.Greater(t, st.count("aiproxy-requests-chunks"), 1)
	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("indexed")))

	rec, err := s.Reader().Get(context.Background(), e.EventID, GetOptions{})
	require.NoError(t, err)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, string(e.RequestBody), string(rec.Request))
	assert.JSONEq(t, `{"id":"c1","object":"chat.completion","created":1,"model":"qwen","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"Hi","reasoning_content":"hidden thoughts"}}]}`, string(rec.Response))

	var meta map[string]any
	require.NoError(t, json.Unmarshal(rec.Meta, &meta))
	assert.Equal(t, "2026-12-10T09:00:00Z", meta["@timestamp"])
	assert.Equal(t, "192.0.2.50", meta["client"].(map[string]any)["ip"])
	ap := meta["aiproxy"].(map[string]any)
	assert.Equal(t, true, ap["reasoning_excluded"])
	assert.Equal(t, 2e8, ap["time_to_first_token"])
	assert.Equal(t, "success", meta["event"].(map[string]any)["outcome"])

	r, info, err := s.Reader().OpenValue(context.Background(), e.EventID, "request.messages[0].content")
	require.NoError(t, err)
	b, err := io.ReadAll(r)
	require.NoError(t, err)
	assert.Equal(t, big, string(b))
	assert.Equal(t, opText, info.Op)

	r, _, err = s.Reader().OpenValue(context.Background(), e.EventID, "request.model")
	require.NoError(t, err)
	b, _ = io.ReadAll(r)
	assert.Equal(t, "qwen", string(b))

	_, err = s.Reader().Get(context.Background(), NewEventID(start), GetOptions{})
	assert.ErrorIs(t, err, ErrNotFound)
}

func TestReaderMediaReferenceAndOpenValue(t *testing.T) {
	st := newMemStore()
	s, _ := newTestSink(t, st, testSinkConfig(), nil)
	s.Start()
	img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte(strings.Repeat("pixels", 20000)))
	start := time.Date(2026, 12, 10, 9, 0, 0, 0, time.UTC)
	e := chatEntry(t, start, "x")
	e.RequestBody, _ = json.Marshal(map[string]any{"model": "qwen", "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "describe"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}},
	}}}})
	s.Log(e)
	require.NoError(t, s.Close(context.Background()))

	rec, err := s.Reader().Get(context.Background(), e.EventID, GetOptions{})
	require.NoError(t, err)
	assert.Contains(t, string(rec.Request), mediaRefPrefix+e.EventID+"/request.messages[0].content_parts[1].image_url.url")

	rec, err = s.Reader().Get(context.Background(), e.EventID, GetOptions{InlineMedia: true})
	require.NoError(t, err)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, string(e.RequestBody), string(rec.Request))

	r, info, err := s.Reader().OpenValue(context.Background(), e.EventID, "request.messages[0].content_parts[1].image_url.url")
	require.NoError(t, err)
	b, err := io.ReadAll(r)
	require.NoError(t, err)
	assert.Equal(t, img, string(b))
	assert.Equal(t, "image/png", info.Mime)
	assert.Equal(t, len(img), info.Bytes)
}

func TestSinkFallsBackToRawBodiesOnMappingError(t *testing.T) {
	st := newMemStore()
	st.reject = func(op bulkOp) (int, string) {
		if op.Index == "aiproxy-requests" && strings.Contains(string(op.Body), `"request":{"messages"`) {
			return http.StatusBadRequest, "document_parsing_exception"
		}
		return 0, ""
	}
	s, m := newTestSink(t, st, testSinkConfig(), nil)
	s.Start()
	e := chatEntry(t, time.Now(), "hello")
	s.Log(e)
	require.NoError(t, s.Close(context.Background()))

	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("indexed")))
	rec, err := s.Reader().Get(context.Background(), e.EventID, GetOptions{})
	require.NoError(t, err)
	assert.True(t, rec.Complete)
	assert.JSONEq(t, string(e.RequestBody), string(rec.Request))
	assert.Contains(t, string(rec.Meta), `"op":"stringify","path":"request","to":"aiproxy.request_json"`)
	assert.NotContains(t, string(rec.Meta), `"request_json":`)
}

func TestSinkRetriesRejectedDocuments(t *testing.T) {
	st := newMemStore()
	var n atomic.Int32
	st.reject = func(op bulkOp) (int, string) {
		if n.Add(1) <= 1 {
			return http.StatusTooManyRequests, "es_rejected_execution_exception"
		}
		return 0, ""
	}
	s, m := newTestSink(t, st, testSinkConfig(), nil)
	s.Start()
	s.Log(chatEntry(t, time.Now(), "hello"))
	require.NoError(t, s.Close(context.Background()))
	assert.Equal(t, 1, st.count("aiproxy-requests"))
	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("indexed")))
}

func TestSinkDropsWhenQueueFull(t *testing.T) {
	st := newMemStore()
	cfg := testSinkConfig()
	cfg.QueueBytes = 4096
	blocked := make(chan struct{})
	s, m := newTestSink(t, st, cfg, func(ctx context.Context) error {
		<-blocked
		return nil
	})
	s.Start()
	s.Log(chatEntry(t, time.Now(), "a"))
	s.Log(chatEntry(t, time.Now(), "b"))
	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("queued")))
	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("dropped")))
	close(blocked)
	require.NoError(t, s.Close(context.Background()))
	assert.Equal(t, 1, st.count("aiproxy-requests"))
}

func TestSinkRetriesSetupAndDropsAtShutdown(t *testing.T) {
	st := newMemStore()
	var calls atomic.Int32
	s, m := newTestSink(t, st, testSinkConfig(), func(context.Context) error {
		calls.Add(1)
		return errors.New("connection refused")
	})
	s.Start()
	s.Log(chatEntry(t, time.Now(), "a"))
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_ = s.Close(ctx)
	assert.GreaterOrEqual(t, calls.Load(), int32(1))
	assert.Equal(t, 0, st.count("aiproxy-requests"))
	assert.Equal(t, 1.0, testutil.ToFloat64(m.RequestLogEntries.WithLabelValues("dropped")))
	assert.Equal(t, 0.0, testutil.ToFloat64(m.RequestLogConnected))
}

func TestReaderReportsMissingChunks(t *testing.T) {
	st := newMemStore()
	s, _ := newTestSink(t, st, testSinkConfig(), nil)
	s.Start()
	e := chatEntry(t, time.Now(), words(100<<10))
	s.Log(e)
	require.NoError(t, s.Close(context.Background()))
	st.remove("aiproxy-requests-chunks", func(src map[string]any) bool {
		return fieldValue(src, "chunk.seq") != "2"
	})
	rec, err := s.Reader().Get(context.Background(), e.EventID, GetOptions{})
	require.NoError(t, err)
	assert.False(t, rec.Complete)
	assert.Equal(t, []string{"request.messages[0].content"}, rec.Missing)

	r, _, err := s.Reader().OpenValue(context.Background(), e.EventID, "request.messages[0].content")
	require.NoError(t, err)
	_, err = io.ReadAll(r)
	assert.Error(t, err)
}

func TestMetadataOnlyDocument(t *testing.T) {
	e := chatEntry(t, time.Now(), "secret")
	e.Bodies, e.RequestBody, e.ResponseBody = false, nil, nil
	doc := buildDocument(e)
	assert.NotContains(t, doc, "request")
	assert.NotContains(t, doc, "response")
	ap := doc["aiproxy"].(map[string]any)
	assert.Equal(t, "metadata", ap["bodies"])
	assert.Equal(t, 5, ap["usage"].(map[string]any)["total_tokens"])
}

func TestNonJSONBodies(t *testing.T) {
	e := chatEntry(t, time.Now(), "x")
	e.RequestBody = []byte("not json")
	e.ResponseBody = []byte{0xff, 0xfe}
	e.ResponseType = "application/octet-stream"
	doc := buildDocument(e)
	ap := doc["aiproxy"].(map[string]any)
	assert.Equal(t, "not json", ap["request_body"])
	assert.Equal(t, "//4=", ap["response_body_base64"])
}

func TestTemplatesRender(t *testing.T) {
	for _, es := range []bool{true, false} {
		data := templateData{Index: "aiproxy-requests", ChunksIndex: "aiproxy-requests-chunks", Policy: "aiproxy-requests", Elasticsearch: es, RetentionDays: 30, Version: templateVersion}
		for _, name := range []string{"requests.json", "chunks.json", "ilm_policy.json", "ism_policy.json"} {
			b, err := renderTemplate(name, "", data)
			require.NoError(t, err, name)
			assert.Equal(t, es && name != "ism_policy.json" && name != "ilm_policy.json", strings.Contains(string(b), "index.lifecycle.name"), name)
		}
	}
	b, err := renderTemplate("ism_policy.json", "", templateData{Index: "x", ChunksIndex: "x-chunks", Version: 3, RetentionDays: 7})
	require.NoError(t, err)
	var p struct {
		Policy json.RawMessage `json:"policy"`
	}
	require.NoError(t, json.Unmarshal(b, &p))
	assert.Equal(t, 3, ismVersion(p.Policy))
}
