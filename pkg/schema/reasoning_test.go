package schema

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func chatBody(t *testing.T, tr Translator, in string) map[string]any {
	t.Helper()
	var req ChatRequest
	require.NoError(t, json.Unmarshal([]byte(in), &req))
	br, err := tr.ChatBackendRequest(&req)
	require.NoError(t, err)
	var out map[string]any
	require.NoError(t, json.Unmarshal(br.Body, &out))
	return out
}

func TestReasoning_LlamaCPP(t *testing.T) {
	tr := &LlamaCPPTranslator{}
	b := chatBody(t, tr, `{"model":"m","messages":[],"reasoning":{"effort":"high","max_tokens":500}}`)
	assert.Equal(t, "high", b["reasoning_effort"])
	assert.EqualValues(t, 500, b["reasoning_budget_tokens"])
	assert.NotContains(t, b, "reasoning")

	b = chatBody(t, tr, `{"model":"m","messages":[],"reasoning":{"enabled":false}}`)
	assert.Equal(t, "none", b["reasoning_effort"])

	b = chatBody(t, tr, `{"model":"m","messages":[],"reasoning_effort":"low","reasoning":{"effort":"high"},"reasoning_budget_tokens":9}`)
	assert.Equal(t, "low", b["reasoning_effort"])
	assert.EqualValues(t, 9, b["reasoning_budget_tokens"])
}

func TestReasoning_VLLM(t *testing.T) {
	tr := &VLLMTranslator{}
	b := chatBody(t, tr, `{"model":"m","messages":[],"chat_template_kwargs":{"x":1},"reasoning":{"effort":"none"}}`)
	assert.Equal(t, map[string]any{"x": float64(1), "enable_thinking": false, "thinking": false}, b["chat_template_kwargs"])
	assert.NotContains(t, b, "reasoning_effort")

	b = chatBody(t, tr, `{"model":"m","messages":[],"reasoning":{"effort":"medium","exclude":true,"max_tokens":64}}`)
	assert.Equal(t, "medium", b["reasoning_effort"])
	assert.Equal(t, false, b["include_reasoning"])
	assert.EqualValues(t, 64, b["thinking_token_budget"])
}

func TestReasoning_OpenAIForwards(t *testing.T) {
	b := chatBody(t, &OpenAITranslator{}, `{"model":"m","messages":[],"reasoning":{"effort":"high"}}`)
	assert.Equal(t, map[string]any{"effort": "high"}, b["reasoning"])
}

func TestReasoning_Anthropic(t *testing.T) {
	tr := &AnthropicTranslator{}
	b := chatBody(t, tr, `{"model":"m","max_tokens":10000,"temperature":0.3,"messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"}}`)
	assert.Equal(t, map[string]any{"type": "enabled", "budget_tokens": float64(8000)}, b["thinking"])
	assert.NotContains(t, b, "temperature")

	b = chatBody(t, tr, `{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}`)
	assert.Equal(t, map[string]any{"type": "enabled", "budget_tokens": float64(1024)}, b["thinking"])
	assert.EqualValues(t, 2048, b["max_tokens"])

	b = chatBody(t, tr, `{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning":{"enabled":false}}`)
	assert.NotContains(t, b, "thinking")
}

func TestReasoning_Google(t *testing.T) {
	tr := &GoogleTranslator{}
	cfg := func(in string) any {
		return chatBody(t, tr, in)["generationConfig"].(map[string]any)["thinkingConfig"]
	}
	assert.Equal(t, map[string]any{"thinkingBudget": float64(24576), "includeThoughts": true}, cfg(`{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"}}`))
	assert.Equal(t, map[string]any{"thinkingBudget": float64(0)}, cfg(`{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"none"}}`))
	assert.Equal(t, map[string]any{"thinkingBudget": float64(300)}, cfg(`{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning":{"max_tokens":300,"exclude":true}}`))
	assert.Nil(t, cfg(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
}

func TestReasoning_Ollama(t *testing.T) {
	tr := &OllamaTranslator{}
	assert.Equal(t, false, chatBody(t, tr, `{"model":"m","messages":[],"reasoning_effort":"none"}`)["think"])
	assert.Equal(t, true, chatBody(t, tr, `{"model":"m","messages":[],"reasoning":{"enabled":true}}`)["think"])
	assert.NotContains(t, chatBody(t, tr, `{"model":"m","messages":[]}`), "think")
}
