package reqlog

import (
	"encoding/base64"
	"encoding/json"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var testLimits = Limits{MainBytes: 64 << 10, TextChunkBytes: 16 << 10, RawChunkBytes: 8 << 10}

func words(n int) string {
	var b strings.Builder
	for b.Len() < n {
		b.WriteString("lorem ipsum dolor sit amet, ünïcödé 字符 ")
	}
	return b.String()[:cutText(b.String(), 0, n, false)]
}

func testDoc(t *testing.T, reqJSON, respJSON string) map[string]any {
	t.Helper()
	id := NewEventID(time.Date(2026, 12, 10, 9, 0, 0, 0, time.UTC))
	doc := map[string]any{
		"@timestamp": "2026-12-10T09:00:00Z",
		"event":      map[string]any{"id": id},
		"aiproxy":    map[string]any{"request_id": "req-1", "route": "chat_completions", "pool": "qwen"},
	}
	if reqJSON != "" {
		v, err := decodeValue([]byte(reqJSON))
		require.NoError(t, err)
		doc["request"] = v
	}
	if respJSON != "" {
		v, err := decodeValue([]byte(respJSON))
		require.NoError(t, err)
		doc["response"] = v
	}
	return doc
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := marshal(v)
	require.NoError(t, err)
	return string(b)
}

// roundTrip splits doc, decodes the chunks and rebuilds the record.
func roundTrip(t *testing.T, doc map[string]any, media MediaMode, safe, inline bool, drop func(chunkDoc) bool) (*splitResult, *Record) {
	t.Helper()
	res, err := split(doc, testLimits, media, safe)
	require.NoError(t, err)
	assert.LessOrEqual(t, len(res.Main.Body), testLimits.MainBytes)
	var chunks []chunkDoc
	for _, c := range res.Chunks {
		var cd chunkDoc
		require.NoError(t, json.Unmarshal(c.Body, &cd))
		assert.LessOrEqual(t, cd.Chunk.Bytes, max(testLimits.TextChunkBytes, testLimits.RawChunkBytes))
		assert.True(t, utf8.ValidString(cd.Text+cd.Raw))
		if drop != nil && drop(cd) {
			continue
		}
		chunks = append(chunks, cd)
	}
	rec, err := rebuild(res.Main.Body, chunks, inline)
	require.NoError(t, err)
	return res, rec
}

func TestSplitSmallDocumentUnchanged(t *testing.T) {
	req := `{"model":"qwen","messages":[{"role":"user","content":"hi"}],"seed":12345678901234567890,"temperature":0.70}`
	resp := `{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"hello"}}]}`
	res, rec := roundTrip(t, testDoc(t, req, resp), MediaKeep, false, true, nil)
	assert.Empty(t, res.Chunks)
	assert.True(t, rec.Complete)
	assert.JSONEq(t, req, string(rec.Request))
	assert.Contains(t, string(rec.Request), "12345678901234567890")
	assert.Contains(t, string(rec.Request), "0.70")
	assert.JSONEq(t, resp, string(rec.Response))
}

func TestSplitLargeTextRoundTrip(t *testing.T) {
	big := words(300 << 10)
	req := mustJSON(t, map[string]any{"model": "qwen", "messages": []any{
		map[string]any{"role": "system", "content": "be brief"},
		map[string]any{"role": "user", "content": big},
	}})
	resp := mustJSON(t, map[string]any{"choices": []any{map[string]any{"index": 0, "message": map[string]any{"content": words(100 << 10)}}}})
	res, rec := roundTrip(t, testDoc(t, req, resp), MediaKeep, false, true, nil)
	assert.NotEmpty(t, res.Chunks)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, req, string(rec.Request))
	assert.JSONEq(t, resp, string(rec.Response))

	var main map[string]any
	require.NoError(t, json.Unmarshal(res.Main.Body, &main))
	assert.Equal(t, true, main["aiproxy"].(map[string]any)["chunked"])
	content := main["request"].(map[string]any)["messages"].([]any)[1].(map[string]any)["content"].(string)
	assert.LessOrEqual(t, len(content), previewBytes)
	assert.True(t, strings.HasPrefix(big, content))
}

func TestSplitContentPartsAndMedia(t *testing.T) {
	img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte(strings.Repeat("\x89PNG-bytes", 3000)))
	audio := base64.StdEncoding.EncodeToString([]byte(strings.Repeat("RIFF", 2000)))
	req := mustJSON(t, map[string]any{"model": "qwen", "messages": []any{
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "what is in"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}},
			map[string]any{"type": "text", "text": "this picture?"},
			map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": audio, "format": "wav"}},
		}},
	}})

	res, rec := roundTrip(t, testDoc(t, req, ""), MediaKeep, false, true, nil)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, req, string(rec.Request))

	var main map[string]any
	require.NoError(t, json.Unmarshal(res.Main.Body, &main))
	msg := main["request"].(map[string]any)["messages"].([]any)[0].(map[string]any)
	assert.Equal(t, "what is in\nthis picture?", msg["content"])
	url := msg["content_parts"].([]any)[1].(map[string]any)["image_url"].(map[string]any)["url"].(string)
	assert.True(t, strings.HasPrefix(url, mediaRefPrefix))
	manifest := main["aiproxy"].(map[string]any)["manifest"].([]any)
	mimes := map[string]bool{}
	for _, e := range manifest {
		if m, ok := e.(map[string]any)["mime"].(string); ok {
			mimes[m] = true
		}
	}
	assert.Equal(t, map[string]bool{"image/png": true, "audio/wav": true}, mimes)

	_, rec = roundTrip(t, testDoc(t, req, ""), MediaKeep, false, false, func(c chunkDoc) bool { return c.Chunk.Encoding == opMedia })
	assert.True(t, rec.Complete)
	assert.Contains(t, string(rec.Request), mediaRefPrefix)

	res, rec = roundTrip(t, testDoc(t, req, ""), MediaDigest, false, true, nil)
	assert.Empty(t, res.Chunks)
	assert.True(t, rec.Complete)
	assert.Len(t, rec.Omitted, 2)
	assert.Contains(t, string(rec.Request), mediaOmittedPrefix+"sha256:"+sha256Hex(img))
}

func TestSplitLargeArray(t *testing.T) {
	var data []any
	for i := range 200 {
		vec := make([]any, 64)
		for j := range vec {
			vec[j] = json.Number("0.0123456789")
		}
		data = append(data, map[string]any{"index": json.Number(strconv.Itoa(i)), "embedding": vec})
	}
	resp := mustJSON(t, map[string]any{"object": "list", "data": data})
	res, rec := roundTrip(t, testDoc(t, `{"input":"x"}`, resp), MediaKeep, false, true, nil)
	assert.NotEmpty(t, res.Chunks)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, resp, string(rec.Response))
}

func TestSplitSafeMode(t *testing.T) {
	img := "data:image/jpeg;base64," + strings.Repeat("QUJD", 1000)
	req := mustJSON(t, map[string]any{"model": json.Number("7"), "messages": []any{
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}}}},
		map[string]any{"role": "user", "content": words(200 << 10)},
	}})
	res, rec := roundTrip(t, testDoc(t, req, `{"error":{"code":500}}`), MediaKeep, true, true, nil)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, req, string(rec.Request))
	assert.JSONEq(t, `{"error":{"code":500}}`, string(rec.Response))

	var main map[string]any
	require.NoError(t, json.Unmarshal(res.Main.Body, &main))
	assert.NotContains(t, main, "request")
	assert.IsType(t, "", main["aiproxy"].(map[string]any)["request_json"])
}

func TestRebuildMissingAndCorruptChunks(t *testing.T) {
	req := mustJSON(t, map[string]any{"messages": []any{map[string]any{"role": "user", "content": words(200 << 10)}}})
	_, rec := roundTrip(t, testDoc(t, req, ""), MediaKeep, false, true, func(c chunkDoc) bool { return c.Chunk.Seq == 2 })
	assert.False(t, rec.Complete)
	assert.Equal(t, []string{"request.messages[0].content"}, rec.Missing)

	doc := testDoc(t, req, "")
	res, err := split(doc, testLimits, MediaKeep, false)
	require.NoError(t, err)
	var chunks []chunkDoc
	for _, c := range res.Chunks {
		var cd chunkDoc
		require.NoError(t, json.Unmarshal(c.Body, &cd))
		if cd.Chunk.Seq == 1 {
			cd.Text = "X" + cd.Text[1:]
		}
		chunks = append(chunks, cd)
	}
	rec, err = rebuild(res.Main.Body, chunks, true)
	require.NoError(t, err)
	assert.False(t, rec.Complete)
}

func TestPathRoundTrip(t *testing.T) {
	p := Path{{Key: "request"}, {Key: "a.b[c]\\"}}.Index(3).Key("content")
	s := p.String()
	assert.Equal(t, `request.a\.b\[c\]\\[3].content`, s)
	back, err := ParsePath(s)
	require.NoError(t, err)
	assert.Equal(t, p, back)
}

func TestCutTextKeepsRunes(t *testing.T) {
	s := strings.Repeat("字", 1000)
	for _, n := range []int{1, 2, 4, 100, 1001} {
		for off := 0; off < len(s); {
			end := cutText(s, off, n, true)
			require.Greater(t, end, off)
			require.True(t, utf8.ValidString(s[off:end]))
			off = end
		}
	}
}

func TestEventIDTime(t *testing.T) {
	ts := time.Date(2026, 12, 10, 9, 30, 0, 123e6, time.UTC)
	id := NewEventID(ts)
	got, ok := eventTime(id)
	require.True(t, ok)
	assert.True(t, got.Equal(ts))
	assert.NotEqual(t, id, NewEventID(ts))
}
