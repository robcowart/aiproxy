package schema

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOpenAITranslator_EmbeddingsAndRerank(t *testing.T) {
	tr := &OpenAITranslator{}
	embReq := &EmbeddingsRequest{Model: "m", Input: json.RawMessage(`"hello"`)}
	br, err := tr.EmbeddingsBackendRequest(embReq)
	assert.NoError(t, err)
	assert.Equal(t, "/v1/embeddings", br.Path)

	embResp, err := tr.EmbeddingsResponseFromBytes([]byte(`{"object":"list","model":"m","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}]}`))
	assert.NoError(t, err)
	assert.Len(t, embResp.Data, 1)

	rrReq := &RerankRequest{Model: "m", Query: "q", Documents: []string{"a", "b"}}
	br, err = tr.RerankBackendRequest(rrReq)
	assert.NoError(t, err)
	assert.Equal(t, "/v1/rerank", br.Path)

	rrResp, err := tr.RerankResponseFromBytes([]byte(`{"object":"list","model":"m","results":[{"index":0,"relevance_score":0.9}]}`))
	assert.NoError(t, err)
	assert.Equal(t, float64(0.9), rrResp.Results[0].RelevanceScore)
}

func TestOpenAITranslator_ForwardsReasoningRequestFields(t *testing.T) {
	tr := &OpenAITranslator{}
	include := true
	req := &ChatRequest{
		Model:              "m",
		Messages:           []Message{{Role: "assistant", Content: json.RawMessage(`"hi"`), Reasoning: "thought"}},
		ReasoningFormat:    "auto",
		IncludeReasoning:   &include,
		ChatTemplateKwargs: json.RawMessage(`{"enable_thinking":true}`),
	}
	NormalizeChatRequest(req)
	br, err := tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	assert.Contains(t, string(br.Body), `"reasoning_content":"thought"`)
	assert.NotContains(t, string(br.Body), `"reasoning":`)
	assert.Contains(t, string(br.Body), `"reasoning_format":"auto"`)
	assert.Contains(t, string(br.Body), `"include_reasoning":true`)
	assert.Contains(t, string(br.Body), `"enable_thinking":true`)
}

func TestOpenAITranslator_DoesNotRewriteVLLM(t *testing.T) {
	tr := &OpenAITranslator{}
	body := []byte(`{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"pong","reasoning":"step one"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":3},"metrics":{"time_to_first_token_ms":10,"generation_time_ms":20}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Empty(t, resp.Choices[0].Message.ReasoningContent)
	assert.Empty(t, resp.Timings)
}
