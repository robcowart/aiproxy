package reqlog

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func sse(frames ...string) []byte {
	var b strings.Builder
	b.WriteString(": keepalive\n\n")
	for _, f := range frames {
		b.WriteString("data: " + f + "\n\n")
	}
	return []byte(b.String())
}

func TestAssembleChatStream(t *testing.T) {
	body := sse(
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"think "}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"more","content":"Hel"},"logprobs":{"content":[{"token":"Hel"}]}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"lo","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_","arguments":""}}]},"logprobs":{"content":[{"token":"lo"}]}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":"}}]}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8},"timings":{"predicted_n":5}}`,
		`[DONE]`,
	)
	got := assembleStream(body)
	assert.JSONEq(t, `{
		"id":"c1","object":"chat.completion","created":1,"model":"m",
		"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8},"timings":{"predicted_n":5},
		"choices":[{"index":0,"finish_reason":"tool_calls",
			"logprobs":{"content":[{"token":"Hel"},{"token":"lo"}]},
			"message":{"role":"assistant","content":"Hello","reasoning_content":"think more",
				"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}]
	}`, mustJSON(t, got))
}

func TestAssembleStreamErrorChunk(t *testing.T) {
	body := sse(
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"par"}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","error":{"message":"boom","code":502},"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}`,
	)
	got := assembleStream(body)
	assert.Equal(t, "boom", got["error"].(map[string]any)["message"])
	ch := got["choices"].([]any)[0].(map[string]any)
	assert.Equal(t, "error", ch["finish_reason"])
	assert.Equal(t, "par", ch["message"].(map[string]any)["content"])
}

func TestAssembleTextCompletionAndInfill(t *testing.T) {
	got := assembleStream(sse(
		`{"id":"t1","object":"text_completion","choices":[{"index":0,"text":"foo","finish_reason":null}]}`,
		`{"id":"t1","object":"text_completion","choices":[{"index":0,"text":"bar","finish_reason":"stop"}]}`,
		`[DONE]`,
	))
	assert.JSONEq(t, `{"id":"t1","object":"text_completion","choices":[{"index":0,"text":"foobar","finish_reason":"stop"}]}`, mustJSON(t, got))

	got = assembleStream(sse(
		`{"content":"func ","stop":false,"tokens":[1]}`,
		`{"content":"main()","stop":false,"tokens":[2]}`,
		`{"content":"","stop":true,"tokens_predicted":2,"timings":{"predicted_n":2}}`,
	))
	assert.JSONEq(t, `{"content":"func main()","stop":true,"tokens":[1,2],"tokens_predicted":2,"timings":{"predicted_n":2}}`, mustJSON(t, got))
}

func TestAssembleUnknownStreamKeepsFrames(t *testing.T) {
	got := assembleStream(sse(`{"type":"x"}`, `not json`))
	assert.Equal(t, "aiproxy.stream", got["object"])
	assert.Equal(t, []string{`{"type":"x"}`, `not json`}, got["frames"])
}
