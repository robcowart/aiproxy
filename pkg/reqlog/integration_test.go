package reqlog

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/robcowart/aiproxy/pkg/metrics"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
)

// Run against real clusters with security off, for example:
// AIPROXY_TEST_ELASTICSEARCH=http://localhost:9200 AIPROXY_TEST_OPENSEARCH=http://localhost:9201 go test -run Integration ./pkg/reqlog/
func TestIntegration(t *testing.T) {
	for output, env := range map[string]string{"elasticsearch": "AIPROXY_TEST_ELASTICSEARCH", "opensearch": "AIPROXY_TEST_OPENSEARCH"} {
		t.Run(output, func(t *testing.T) {
			url := os.Getenv(env)
			if url == "" {
				t.Skip(env + " not set")
			}
			integrationRun(t, output, url)
		})
	}
}

func integrationRun(t *testing.T, output, url string) {
	ctx := context.Background()
	suffix := make([]byte, 4)
	_, _ = rand.Read(suffix)
	cfg := testSinkConfig()
	cfg.Output = output
	cfg.Addresses = []string{url}
	cfg.Index = "aiproxy-it-" + hex.EncodeToString(suffix)
	cfg.Template.Overwrite = "if_newer"
	cfg.Policy.Overwrite = "if_newer"
	cfg.Policy.Name = cfg.Index
	cfg.Policy.RetentionDays = 1
	cfg.MainDocumentBytes = 1 << 20
	cfg.TextChunkBytes = 256 << 10
	cfg.RawChunkBytes = 1 << 20
	cfg.Bulk.FlushBytes = 5 << 20
	t.Cleanup(func() { integrationCleanup(url, output, cfg.Index) })

	log := zap.NewExample()
	m := metrics.New()
	s, err := New(ctx, cfg, log, m)
	require.NoError(t, err)
	s.Start()

	start := time.Now().UTC().Truncate(time.Millisecond)
	text := chatEntry(t, start, words(3<<20))

	img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte(strings.Repeat("pixels!", 300000)))
	media := chatEntry(t, start.Add(time.Millisecond), "x")
	media.RequestBody, _ = json.Marshal(map[string]any{"model": "qwen", "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "describe"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}},
	}}}})

	msgs := make([]any, 3000)
	for i := range msgs {
		msgs[i] = map[string]any{"role": "user", "content": fmt.Sprintf("message %d %s", i, words(400))}
	}
	array := chatEntry(t, start.Add(2*time.Millisecond), "x")
	array.RequestBody, _ = json.Marshal(map[string]any{"model": "qwen", "messages": msgs})

	conflict := chatEntry(t, start.Add(3*time.Millisecond), "x")
	conflict.RequestBody = []byte(`{"model":"qwen","messages":"hi"}`)

	corpus := mappingEntries()
	entries := append([]*Entry{text, media, array, conflict}, corpus...)
	for _, e := range entries {
		s.Log(e)
	}
	closeCtx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	require.NoError(t, s.Close(closeCtx))
	require.NoError(t, integrationRefresh(url, cfg.Index))

	r := s.Reader()
	for _, e := range entries[:4] {
		rec, err := r.Get(ctx, e.EventID, GetOptions{InlineMedia: true})
		require.NoError(t, err, e.EventID)
		assert.True(t, rec.Complete, rec.Missing)
		assert.JSONEq(t, string(e.RequestBody), string(rec.Request))
		assert.NotEmpty(t, rec.Response)
	}

	for _, e := range corpus {
		rec, err := r.Get(ctx, e.EventID, GetOptions{})
		require.NoError(t, err)
		assert.True(t, rec.Complete, rec.Missing)
		assert.NotContains(t, string(rec.Meta), `"to":"aiproxy.re`, "mapping error for route %s", e.Route)
	}

	rc, info, err := r.OpenValue(ctx, media.EventID, "request.messages[0].content_parts[1].image_url.url")
	require.NoError(t, err)
	b, err := io.ReadAll(rc)
	require.NoError(t, err)
	assert.Equal(t, img, string(b))
	assert.Equal(t, "image/png", info.Mime)

	rec, err := r.Get(ctx, conflict.EventID, GetOptions{})
	require.NoError(t, err)
	var meta map[string]any
	require.NoError(t, json.Unmarshal(rec.Meta, &meta))
	assert.Contains(t, mustJSON(t, meta["aiproxy"]), `"op":"stringify"`)

	explain := url + "/.ds-" + cfg.Index + "-*/_ilm/explain"
	if output == "opensearch" {
		explain = url + "/_plugins/_ism/explain/.ds-" + cfg.Index + "-*"
	}
	require.Eventually(t, func() bool {
		resp, err := http.Get(explain)
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return strings.Count(string(b), `"`+cfg.Index+`"`) >= 2
	}, 30*time.Second, 500*time.Millisecond, "lifecycle policy not attached to both data streams")

	m2 := metrics.New()
	s2, err := New(ctx, cfg, log, m2)
	require.NoError(t, err)
	s2.Start()
	require.Eventually(t, func() bool { return testutil.ToFloat64(m2.RequestLogConnected) == 1 }, 30*time.Second, 100*time.Millisecond)
	require.NoError(t, s2.Close(ctx))
}

func integrationRefresh(url, index string) error {
	req, _ := http.NewRequest(http.MethodPost, url+"/"+index+","+index+"-chunks/_refresh", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("refresh: %s %s", resp.Status, b)
	}
	return nil
}

func integrationCleanup(url, output, index string) {
	paths := []string{"/_data_stream/" + index, "/_data_stream/" + index + "-chunks", "/_index_template/" + index, "/_index_template/" + index + "-chunks"}
	if output == "elasticsearch" {
		paths = append(paths, "/_ilm/policy/"+index)
	} else {
		paths = append(paths, "/_plugins/_ism/policies/"+index)
	}
	for _, p := range paths {
		req, _ := http.NewRequest(http.MethodDelete, url+p, nil)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
		}
	}
}
