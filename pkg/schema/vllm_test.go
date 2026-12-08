package schema

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestVLLMTranslator_NameAndHealth(t *testing.T) {
	tr := &VLLMTranslator{}
	assert.Equal(t, "vllm", tr.Name())
	assert.Equal(t, "/health", tr.HealthPath())
}

func TestVLLMTranslator_ResponseBecomesTimings(t *testing.T) {
	tr := &VLLMTranslator{}
	body := []byte(`{
		"id":"1","object":"chat.completion","created":1,"model":"qwen",
		"choices":[{"index":0,"message":{"role":"assistant","content":"pong","reasoning":"step one"},"finish_reason":"stop"}],
		"usage":{
			"prompt_tokens":517,
			"total_tokens":62743,
			"completion_tokens":62226,
			"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":0,"multimodal_tokens":null},
			"completion_tokens_details":{"reasoning_tokens":17803}
		},
		"metrics":{
			"time_to_first_token_ms":2436.0381569713354,
			"time_to_first_content_token_ms":null,
			"generation_time_ms":260105.5431040004,
			"queue_time_ms":0.12551899999380112,
			"mean_itl_ms":4.180081046267584,
			"tokens_per_second":237.01388443359025,
			"speculative_decoding":{
				"num_draft_tokens":77172,
				"num_accepted_draft_tokens":36502
			}
		}
	}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Equal(t, "step one", resp.Choices[0].Message.ReasoningContent)
	assert.Equal(t, 17803, reasoningTokens(t, resp.Usage))

	var timings llamaTimings
	assert.NoError(t, json.Unmarshal(resp.Timings, &timings))
	assert.Equal(t, 517, timings.PromptN)
	assert.Equal(t, 0, timings.CacheN)
	assert.Equal(t, 62226, timings.PredictedN)
	assert.InDelta(t, 2436.0381569713354-0.12551899999380112, timings.PromptMs, 1e-6)
	assert.InDelta(t, 260105.5431040004, timings.PredictedMs, 1e-6)
	assert.InDelta(t, 4.180081046267584, timings.PredictedPerTokenMs, 1e-9)
	assert.InDelta(t, float64(62226)/260105.5431040004*1000, timings.PredictedPerSecond, 1e-6)
	assert.Equal(t, 77172, timings.DraftN)
	assert.Equal(t, 36502, timings.DraftNAccepted)

	out, err := json.Marshal(resp)
	assert.NoError(t, err)
	assert.NotContains(t, string(out), `"metrics"`)
	assert.NotContains(t, string(out), `"reasoning":`)
}

func TestVLLMTranslator_StreamReasoningAndNullContent(t *testing.T) {
	tr := &VLLMTranslator{}
	sse := "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":null,\"reasoning\":\"think\"}}]}\n\n" +
		"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[]," +
		"\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":3,\"completion_tokens_details\":{\"reasoning_tokens\":2}}," +
		"\"metrics\":{\"time_to_first_token_ms\":10,\"generation_time_ms\":20,\"queue_time_ms\":1,\"mean_itl_ms\":6.5}}\n\n" +
		"data: [DONE]\n\n"
	r, err := tr.NewChatStreamReader(nopCloser{strings.NewReader(sse)})
	assert.NoError(t, err)
	var all [][]byte
	for {
		chunks, done, err := r.Next()
		assert.NoError(t, err)
		all = append(all, chunks...)
		if done {
			break
		}
	}
	assert.Len(t, all, 2)
	assert.Contains(t, string(all[0]), `"reasoning_content":"think"`)
	assert.NotContains(t, string(all[0]), `"content"`)
	var last ChatStreamChunk
	assert.NoError(t, json.Unmarshal(all[1], &last))
	var timings llamaTimings
	assert.NoError(t, json.Unmarshal(last.Timings, &timings))
	assert.InDelta(t, 9, timings.PromptMs, 1e-9)
	assert.InDelta(t, 20, timings.PredictedMs, 1e-9)
	assert.Equal(t, 3, timings.PredictedN)
	assert.InDelta(t, 6.5, timings.PredictedPerTokenMs, 1e-9)
}

func TestVLLMTranslator_KeepsBackendTimings(t *testing.T) {
	tr := &VLLMTranslator{}
	body := []byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"timings":{"prompt_n":1,"prompt_ms":2,"predicted_n":3,"predicted_ms":4},"metrics":{"generation_time_ms":99}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.JSONEq(t, `{"prompt_n":1,"prompt_ms":2,"predicted_n":3,"predicted_ms":4}`, string(resp.Timings))
}

func TestLlamaCPPTranslator_DoesNotRewriteVLLM(t *testing.T) {
	tr := &LlamaCPPTranslator{}
	body := []byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"pong","reasoning":"step one"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":3},"metrics":{"time_to_first_token_ms":10,"generation_time_ms":20}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Empty(t, resp.Choices[0].Message.ReasoningContent)
	assert.Empty(t, resp.Timings)
}

func reasoningTokens(t *testing.T, usage *Usage) int {
	t.Helper()
	var details struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	}
	assert.NoError(t, json.Unmarshal(usage.CompletionTokensDetails, &details))
	return details.ReasoningTokens
}
