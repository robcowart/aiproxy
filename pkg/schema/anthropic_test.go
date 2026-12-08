package schema

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAnthropicTranslator_ChatRequest(t *testing.T) {
	tr := &AnthropicTranslator{}
	mx := 128
	req := &ChatRequest{
		Model:     "claude-3",
		MaxTokens: &mx,
		Messages: []Message{
			{Role: "system", Content: json.RawMessage(`"be terse"`)},
			{Role: "user", Content: json.RawMessage(`"hi"`)},
		},
	}
	br, err := tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	assert.Equal(t, "/v1/messages", br.Path)
	assert.Equal(t, "2023-06-01", br.Headers.Get("anthropic-version"))
	body := string(br.Body)
	assert.Contains(t, body, `"system":"be terse"`)
	assert.Contains(t, body, `"max_tokens":128`)
}

func TestAnthropicTranslator_ChatResponseIncludesReasoning(t *testing.T) {
	tr := &AnthropicTranslator{}
	body := []byte(`{"id":"m1","model":"claude","role":"assistant","content":[{"type":"thinking","thinking":"thought"},{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Equal(t, "thought", resp.Choices[0].Message.ReasoningContent)
	var content string
	assert.NoError(t, json.Unmarshal(resp.Choices[0].Message.Content, &content))
	assert.Equal(t, "hello", content)
	assert.Equal(t, "stop", resp.Choices[0].FinishReason)
	assert.Equal(t, 8, resp.Usage.TotalTokens)
}

func TestAnthropicTranslator_Stream(t *testing.T) {
	tr := &AnthropicTranslator{}
	sse := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude\",\"usage\":{\"input_tokens\":11}}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"thinking\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"ponder\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":1,\"content_block\":{\"type\":\"text\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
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
	joined := ""
	for _, c := range all {
		joined += string(c) + "|"
	}
	assert.Contains(t, joined, `"role":"assistant"`)
	assert.Contains(t, joined, `"reasoning_content":"ponder"`)
	assert.Contains(t, joined, `"content":"hi"`)
	assert.Contains(t, joined, `"finish_reason":"stop"`)

	var last ChatStreamChunk
	assert.NoError(t, json.Unmarshal(all[len(all)-1], &last))
	assert.Empty(t, last.Choices)
	assert.NotNil(t, last.Usage)
	assert.Equal(t, 11, last.Usage.PromptTokens)
	assert.Equal(t, 4, last.Usage.CompletionTokens)
	assert.Equal(t, 15, last.Usage.TotalTokens)
}

func TestAnthropicTranslator_CacheTokens(t *testing.T) {
	tr := &AnthropicTranslator{}
	body := []byte(`{"id":"m1","model":"claude","role":"assistant","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":40,"output_tokens":7}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Equal(t, 55, resp.Usage.PromptTokens)
	assert.Equal(t, 7, resp.Usage.CompletionTokens)
	assert.Equal(t, 62, resp.Usage.TotalTokens)
	assert.JSONEq(t, `{"cached_tokens":40}`, string(resp.Usage.PromptTokensDetails))

	sse := "event: message_start\ndata: {\"message\":{\"id\":\"m1\",\"model\":\"claude\",\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":5}}}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	rd, err := tr.NewChatStreamReader(nopCloser{strings.NewReader(sse)})
	assert.NoError(t, err)
	var all [][]byte
	for {
		chunks, done, err := rd.Next()
		assert.NoError(t, err)
		all = append(all, chunks...)
		if done {
			break
		}
	}
	var last ChatStreamChunk
	assert.NoError(t, json.Unmarshal(all[len(all)-1], &last))
	assert.Equal(t, 55, last.Usage.PromptTokens)
	assert.Equal(t, 7, last.Usage.CompletionTokens)
	assert.Equal(t, 62, last.Usage.TotalTokens)
	assert.JSONEq(t, `{"cached_tokens":40}`, string(last.Usage.PromptTokensDetails))
}

func TestAnthropicTranslator_Tools(t *testing.T) {
	tr := &AnthropicTranslator{}
	req := &ChatRequest{
		Model:      "claude-3",
		ToolChoice: json.RawMessage(`"required"`),
		Tools:      json.RawMessage(`[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object"}}}]`),
		Messages: []Message{
			{Role: "user", Content: json.RawMessage(`"weather?"`)},
			{Role: "assistant", ToolCalls: json.RawMessage(`[{"id":"toolu_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]`)},
			{Role: "tool", ToolCallID: "toolu_1", Content: json.RawMessage(`"sunny"`)},
			{Role: "tool", ToolCallID: "toolu_2", Content: json.RawMessage(`"calm"`)},
		},
	}
	br, err := tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	var body anthropicRequest
	assert.NoError(t, json.Unmarshal(br.Body, &body))
	assert.Equal(t, "any", body.ToolChoice.Type)
	assert.Equal(t, "get_weather", body.Tools[0].Name)
	assert.JSONEq(t, `{"type":"object"}`, string(body.Tools[0].InputSchema))
	assert.Equal(t, "tool_use", body.Messages[1].Content[0].Type)
	assert.Equal(t, "toolu_1", body.Messages[1].Content[0].ID)
	assert.JSONEq(t, `{"city":"Paris"}`, string(body.Messages[1].Content[0].Input))
	assert.Len(t, body.Messages, 3)
	assert.Equal(t, "tool_result", body.Messages[2].Content[0].Type)
	assert.Equal(t, "toolu_1", body.Messages[2].Content[0].ToolUseID)
	assert.Equal(t, "tool_result", body.Messages[2].Content[1].Type)

	respBody := []byte(`{"id":"m1","model":"claude","role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"sig"},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}],"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}`)
	resp, err := tr.ChatResponseFromBytes(respBody)
	assert.NoError(t, err)
	assert.Equal(t, "tool_calls", resp.Choices[0].FinishReason)
	assert.Equal(t, "hmm", resp.Choices[0].Message.ReasoningContent)
	assert.Contains(t, string(resp.Choices[0].Message.ToolCalls), `"id":"toolu_1"`)
	assert.Contains(t, string(resp.Choices[0].Message.ProviderState), `"signature":"sig"`)

	replay := &ChatRequest{Model: "claude-3", Messages: []Message{resp.Choices[0].Message}}
	br, err = tr.ChatBackendRequest(replay)
	assert.NoError(t, err)
	assert.Contains(t, string(br.Body), `"signature":"sig"`)
	assert.Contains(t, string(br.Body), `"type":"tool_use"`)

	sse := "event: content_block_start\ndata: {\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":2}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	rd, err := tr.NewChatStreamReader(nopCloser{strings.NewReader(sse)})
	assert.NoError(t, err)
	var all [][]byte
	for {
		chunks, done, err := rd.Next()
		assert.NoError(t, err)
		all = append(all, chunks...)
		if done {
			break
		}
	}
	var callChunk ChatStreamChunk
	assert.NoError(t, json.Unmarshal(all[1], &callChunk))
	assert.Contains(t, string(callChunk.Choices[0].Delta.ToolCalls), "Paris")
	var finish ChatStreamChunk
	assert.NoError(t, json.Unmarshal(all[2], &finish))
	assert.Equal(t, "tool_calls", finish.Choices[0].FinishReason)
}

func TestAnthropicTranslator_UnsupportedEndpoints(t *testing.T) {
	tr := &AnthropicTranslator{}
	_, err := tr.EmbeddingsBackendRequest(&EmbeddingsRequest{})
	assert.True(t, errors.Is(err, ErrUnsupportedEndpoint))
	_, err = tr.RerankBackendRequest(&RerankRequest{})
	assert.True(t, errors.Is(err, ErrUnsupportedEndpoint))
}

func TestAnthropicTranslator_Models(t *testing.T) {
	tr := &AnthropicTranslator{}
	breq, err := tr.ModelsBackendRequest()
	assert.NoError(t, err)
	assert.Equal(t, "/v1/models", breq.Path)

	body := []byte(`{"data":[{"id":"claude-3-5-sonnet-20241022","type":"model","display_name":"Claude 3.5 Sonnet","created_at":"2024-10-22T00:00:00Z"}]}`)
	models, err := tr.ModelsResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Len(t, models, 1)
	assert.Equal(t, "claude-3-5-sonnet-20241022", models[0].ID)
	assert.Equal(t, "anthropic", models[0].OwnedBy)
	assert.Equal(t, int64(1729555200), models[0].Created)
	assert.Contains(t, string(models[0].Meta), `"display_name":"Claude 3.5 Sonnet"`)
}
