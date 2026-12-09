package schema

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGoogleTranslator_ChatRequestRouting(t *testing.T) {
	tr := &GoogleTranslator{}
	req := &ChatRequest{
		Model:    "gemini-2.0",
		Messages: []Message{{Role: "user", Content: json.RawMessage(`"hi"`)}},
	}
	br, err := tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	assert.Contains(t, br.Path, ":generateContent")

	req.Stream = true
	br, err = tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	assert.Contains(t, br.Path, ":streamGenerateContent")
	assert.Contains(t, br.Path, "alt=sse")
}

func TestGoogleTranslator_ChatResponseThought(t *testing.T) {
	tr := &GoogleTranslator{}
	body := []byte(`{"candidates":[{"content":{"parts":[{"text":"ponder","thought":true},{"text":"hi"}]},"finishReason":"STOP","index":0}],"modelVersion":"gemini-2.0","usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Equal(t, "ponder", resp.Choices[0].Message.ReasoningContent)
	var content string
	assert.NoError(t, json.Unmarshal(resp.Choices[0].Message.Content, &content))
	assert.Equal(t, "hi", content)
	assert.Equal(t, "stop", resp.Choices[0].FinishReason)
}

func TestGoogleTranslator_Tools(t *testing.T) {
	tr := &GoogleTranslator{}
	req := &ChatRequest{
		Model:      "gemini-2.0",
		ToolChoice: json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`),
		Tools:      json.RawMessage(`[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object"}}}]`),
		Messages: []Message{
			{Role: "user", Content: json.RawMessage(`"weather?"`)},
			{Role: "assistant", ToolCalls: json.RawMessage(`[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]`)},
			{Role: "tool", ToolCallID: "call_0", Content: json.RawMessage(`"sunny"`)},
			{Role: "tool", ToolCallID: "call_0", Content: json.RawMessage(`{"ok":true}`)},
		},
	}
	br, err := tr.ChatBackendRequest(req)
	assert.NoError(t, err)
	var body geminiRequest
	assert.NoError(t, json.Unmarshal(br.Body, &body))
	assert.Equal(t, "ANY", body.ToolConfig.FunctionCallingConfig.Mode)
	assert.Equal(t, []string{"get_weather"}, body.ToolConfig.FunctionCallingConfig.AllowedFunctionNames)
	assert.Equal(t, "get_weather", body.Tools[0].FunctionDeclarations[0].Name)
	assert.Equal(t, "get_weather", body.Contents[1].Parts[0].FunctionCall.Name)
	assert.JSONEq(t, `{"city":"Paris"}`, string(body.Contents[1].Parts[0].FunctionCall.Args))
	assert.Len(t, body.Contents, 3)
	assert.Equal(t, "get_weather", body.Contents[2].Parts[0].FunctionResponse.Name)
	assert.JSONEq(t, `{"result":"sunny"}`, string(body.Contents[2].Parts[0].FunctionResponse.Response))
	assert.JSONEq(t, `{"ok":true}`, string(body.Contents[2].Parts[1].FunctionResponse.Response))

	respBody := []byte(`{"candidates":[{"content":{"parts":[{"text":"hmm","thought":true,"thoughtSignature":"tsig"},{"functionCall":{"name":"get_weather","args":{"city":"Paris"}},"thoughtSignature":"csig"}]},"finishReason":"STOP","index":0}],"modelVersion":"gemini-2.0"}`)
	resp, err := tr.ChatResponseFromBytes(respBody)
	assert.NoError(t, err)
	assert.Equal(t, "tool_calls", resp.Choices[0].FinishReason)
	assert.Equal(t, "hmm", resp.Choices[0].Message.ReasoningContent)
	assert.Contains(t, string(resp.Choices[0].Message.ToolCalls), `"id":"call_0"`)
	assert.Contains(t, string(resp.Choices[0].Message.ProviderState), `"csig"`)
	assert.Contains(t, string(resp.Choices[0].Message.ProviderState), `"tsig"`)

	replay := &ChatRequest{Model: "gemini-2.0", Messages: []Message{resp.Choices[0].Message}}
	br, err = tr.ChatBackendRequest(replay)
	assert.NoError(t, err)
	assert.Contains(t, string(br.Body), `"thoughtSignature":"csig"`)
	assert.Contains(t, string(br.Body), `"thoughtSignature":"tsig"`)

	sse := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}}]},\"finishReason\":\"STOP\",\"index\":0}],\"modelVersion\":\"gemini-2.0\"}\n\n"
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
	joined := ""
	for _, c := range all {
		joined += string(c)
	}
	assert.Contains(t, joined, `"name":"get_weather"`)
	assert.Contains(t, joined, `"index":0`)
	assert.Contains(t, joined, `"finish_reason":"tool_calls"`)
}

func TestGoogleTranslator_Embeddings(t *testing.T) {
	tr := &GoogleTranslator{}
	req := &EmbeddingsRequest{Model: "text-embedding", Input: json.RawMessage(`["a","b"]`)}
	br, err := tr.EmbeddingsBackendRequest(req)
	assert.NoError(t, err)
	assert.Contains(t, br.Path, ":batchEmbedContents")

	resp, err := tr.EmbeddingsResponseFromBytes([]byte(`{"embeddings":[{"values":[0.1,0.2]},{"values":[0.3,0.4]}]}`))
	assert.NoError(t, err)
	assert.Len(t, resp.Data, 2)
}

func TestGoogleTranslator_RerankUnsupported(t *testing.T) {
	tr := &GoogleTranslator{}
	_, err := tr.RerankBackendRequest(&RerankRequest{})
	assert.True(t, errors.Is(err, ErrUnsupportedEndpoint))
}

func TestGoogleTranslator_Stream(t *testing.T) {
	tr := &GoogleTranslator{}
	sse := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ponder\",\"thought\":true}]},\"index\":0}],\"modelVersion\":\"gemini-2.0\"}\n\n" +
		"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]},\"index\":0}],\"modelVersion\":\"gemini-2.0\"}\n\n" +
		"data: {\"candidates\":[{\"content\":{\"parts\":[]},\"finishReason\":\"STOP\",\"index\":0}],\"modelVersion\":\"gemini-2.0\",\"usageMetadata\":{\"promptTokenCount\":6,\"candidatesTokenCount\":4,\"totalTokenCount\":10}}\n\n"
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
	assert.Equal(t, 6, last.Usage.PromptTokens)
	assert.Equal(t, 4, last.Usage.CompletionTokens)
	assert.Equal(t, 10, last.Usage.TotalTokens)
}

func TestGoogleTranslator_UsageDetails(t *testing.T) {
	tr := &GoogleTranslator{}
	body := []byte(`{"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP","index":0}],"modelVersion":"gemini-2.0","usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":6,"totalTokenCount":35,"thoughtsTokenCount":9,"cachedContentTokenCount":4}}`)
	resp, err := tr.ChatResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Equal(t, 20, resp.Usage.PromptTokens)
	assert.Equal(t, 6, resp.Usage.CompletionTokens)
	assert.Equal(t, 35, resp.Usage.TotalTokens)
	assert.JSONEq(t, `{"cached_tokens":4}`, string(resp.Usage.PromptTokensDetails))
	assert.JSONEq(t, `{"reasoning_tokens":9}`, string(resp.Usage.CompletionTokensDetails))

	sse := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]},\"finishReason\":\"STOP\",\"index\":0}],\"modelVersion\":\"gemini-2.0\",\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":6,\"totalTokenCount\":35,\"thoughtsTokenCount\":9,\"cachedContentTokenCount\":4}}\n\n"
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
	assert.Equal(t, 20, last.Usage.PromptTokens)
	assert.Equal(t, 9, reasoningTokens(t, last.Usage))
	assert.JSONEq(t, `{"cached_tokens":4}`, string(last.Usage.PromptTokensDetails))
}

func TestGoogleTranslator_Models(t *testing.T) {
	tr := &GoogleTranslator{}
	breq, err := tr.ModelsBackendRequest()
	assert.NoError(t, err)
	assert.Equal(t, "/v1beta/models", breq.Path)

	body := []byte(`{"models":[{"name":"models/gemini-1.5-pro","version":"001","displayName":"Gemini 1.5 Pro","inputTokenLimit":1048576,"outputTokenLimit":8192,"temperature":1,"topP":0.95,"topK":64,"supportedGenerationMethods":["generateContent"]}]}`)
	models, err := tr.ModelsResponseFromBytes(body)
	assert.NoError(t, err)
	assert.Len(t, models, 1)
	assert.Equal(t, "gemini-1.5-pro", models[0].ID)
	assert.Equal(t, "google", models[0].OwnedBy)
	assert.Contains(t, string(models[0].Meta), `"name":"models/gemini-1.5-pro"`)
	assert.Contains(t, string(models[0].Meta), `"inputTokenLimit":1048576`)
	assert.Equal(t, 1048576, models[0].ContextLength)
	assert.Equal(t, &ModelTopProvider{MaxCompletionTokens: 8192}, models[0].TopProvider)
	assert.Equal(t, map[string]any{"temperature": 1.0, "top_p": 0.95, "top_k": 64}, models[0].DefaultParameters)
}
