package schema

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// AnthropicTranslator converts between OpenAI chat shape and Anthropic Messages API (/v1/messages). Embeddings and
// rerank are not supported.
type AnthropicTranslator struct{}

// Name implements Translator.
func (*AnthropicTranslator) Name() string { return "anthropic" }

// HealthPath returns the Anthropic /v1/models listing (used as a liveness probe).
func (*AnthropicTranslator) HealthPath() string { return "/v1/models" }

type anthropicMessage struct {
	Role    string          `json:"role"`
	Content []anthropicPart `json:"content"`
}

type anthropicPart struct {
	Type      string           `json:"type"`
	Text      string           `json:"text,omitempty"`
	Thinking  string           `json:"thinking,omitempty"`
	Signature string           `json:"signature,omitempty"`
	Data      string           `json:"data,omitempty"`
	ID        string           `json:"id,omitempty"`
	Name      string           `json:"name,omitempty"`
	Input     json.RawMessage  `json:"input,omitempty"`
	ToolUseID string           `json:"tool_use_id,omitempty"`
	Content   json.RawMessage  `json:"content,omitempty"`
	Source    *anthropicSource `json:"source,omitempty"`
}

type anthropicSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

type anthropicTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"input_schema"`
}

type anthropicToolChoice struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

type anthropicRequest struct {
	Model       string               `json:"model"`
	Messages    []anthropicMessage   `json:"messages"`
	System      string               `json:"system,omitempty"`
	MaxTokens   int                  `json:"max_tokens"`
	Temperature *float64             `json:"temperature,omitempty"`
	TopP        *float64             `json:"top_p,omitempty"`
	Stream      bool                 `json:"stream,omitempty"`
	StopSeq     []string             `json:"stop_sequences,omitempty"`
	Tools       []anthropicTool      `json:"tools,omitempty"`
	ToolChoice  *anthropicToolChoice `json:"tool_choice,omitempty"`
	Thinking    *anthropicThinking   `json:"thinking,omitempty"`
}

type anthropicThinking struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens"`
}

// anthropicMinBudget is the smallest thinking budget the Messages API accepts.
const anthropicMinBudget = 1024

type anthropicResponse struct {
	ID         string          `json:"id"`
	Model      string          `json:"model"`
	Role       string          `json:"role"`
	Content    []anthropicPart `json:"content"`
	StopReason string          `json:"stop_reason"`
	Usage      anthropicUsage  `json:"usage"`
}

// anthropicUsage is the Messages API usage object. input_tokens excludes cache reads and cache writes.
type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

// canonical reports prompt_tokens as the full prompt (uncached input plus cache read and cache creation).
// cached_tokens is the cache-read portion, matching the OpenAI usage shape.
func (u anthropicUsage) canonical() *Usage {
	prompt := u.InputTokens + u.CacheReadInputTokens + u.CacheCreationInputTokens
	return &Usage{
		PromptTokens:        prompt,
		CompletionTokens:    u.OutputTokens,
		TotalTokens:         prompt + u.OutputTokens,
		PromptTokensDetails: cachedTokensJSON(u.CacheReadInputTokens),
	}
}

// ChatBackendRequest translates a canonical chat request to Anthropic Messages.
func (*AnthropicTranslator) ChatBackendRequest(req *ChatRequest) (*BackendRequest, error) {
	a := anthropicRequest{
		Model:       req.Model,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		Stream:      req.Stream,
	}
	if req.MaxTokens != nil {
		a.MaxTokens = *req.MaxTokens
	} else if req.MaxCompletionTok != nil {
		a.MaxTokens = *req.MaxCompletionTok
	} else {
		a.MaxTokens = 1024
	}
	if p := req.reasoningPlan(); p.on() {
		budget := p.budget
		if budget == 0 {
			budget = effortBudget(p.effort, a.MaxTokens)
		}
		budget = max(budget, anthropicMinBudget)
		// The budget is part of max_tokens and must be smaller than it.
		if a.MaxTokens <= budget {
			a.MaxTokens = budget + 1024
		}
		a.Thinking = &anthropicThinking{Type: "enabled", BudgetTokens: budget}
		// Extended thinking rejects a changed temperature or top_p.
		a.Temperature, a.TopP = nil, nil
	}
	if stops, err := decodeStringOrArray(req.Stop); err == nil {
		a.StopSeq = stops
	}
	tools, err := anthropicTools(req.Tools)
	if err != nil {
		return nil, err
	}
	a.Tools = tools
	choice, err := anthropicChoice(req.ToolChoice)
	if err != nil {
		return nil, err
	}
	a.ToolChoice = choice
	if err := appendAnthropicMessages(&a, req.Messages); err != nil {
		return nil, err
	}
	body, err := json.Marshal(a)
	if err != nil {
		return nil, fmt.Errorf("marshal anthropic request: %w", err)
	}
	hdr := http.Header{}
	hdr.Set("anthropic-version", "2023-06-01")
	return &BackendRequest{
		Method:  http.MethodPost,
		Path:    "/v1/messages",
		Body:    body,
		Headers: hdr,
	}, nil
}

// ChatResponseFromBytes parses an Anthropic Messages response into canonical form.
func (*AnthropicTranslator) ChatResponseFromBytes(body []byte) (*ChatResponse, error) {
	var a anthropicResponse
	if err := json.Unmarshal(body, &a); err != nil {
		return nil, fmt.Errorf("parse anthropic response: %w", err)
	}
	text, thinking, calls, state := anthropicAssistant(a.Content)
	contentBytes, _ := json.Marshal(text)
	toolCalls, err := marshalToolCalls(calls)
	if err != nil {
		return nil, err
	}
	finish := anthropicFinishReason(a.StopReason)
	if len(calls) > 0 {
		finish = "tool_calls"
	}
	return &ChatResponse{
		ID:      a.ID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   a.Model,
		Choices: []ChatChoice{{
			Index: 0,
			Message: Message{
				Role:             "assistant",
				Content:          contentBytes,
				ReasoningContent: thinking,
				ToolCalls:        toolCalls,
				ProviderState:    state,
			},
			FinishReason: finish,
		}},
		Usage: a.Usage.canonical(),
	}, nil
}

// NewChatStreamReader parses Anthropic SSE events and emits canonical chunks.
func (*AnthropicTranslator) NewChatStreamReader(body io.ReadCloser) (StreamReader, error) {
	return &anthropicStreamReader{body: body, sse: NewSSEScanner(body), created: time.Now().Unix()}, nil
}

// EmbeddingsBackendRequest returns ErrUnsupportedEndpoint (Anthropic has no embeddings endpoint).
func (*AnthropicTranslator) EmbeddingsBackendRequest(*EmbeddingsRequest) (*BackendRequest, error) {
	return nil, ErrUnsupportedEndpoint
}

// EmbeddingsResponseFromBytes returns ErrUnsupportedEndpoint.
func (*AnthropicTranslator) EmbeddingsResponseFromBytes([]byte) (*EmbeddingsResponse, error) {
	return nil, ErrUnsupportedEndpoint
}

// RerankBackendRequest returns ErrUnsupportedEndpoint.
func (*AnthropicTranslator) RerankBackendRequest(*RerankRequest) (*BackendRequest, error) {
	return nil, ErrUnsupportedEndpoint
}

// RerankResponseFromBytes returns ErrUnsupportedEndpoint.
func (*AnthropicTranslator) RerankResponseFromBytes([]byte) (*RerankResponse, error) {
	return nil, ErrUnsupportedEndpoint
}

// ModelsBackendRequest prepares a GET /v1/models against the Anthropic API.
func (*AnthropicTranslator) ModelsBackendRequest() (*BackendRequest, error) {
	return &BackendRequest{Method: http.MethodGet, Path: "/v1/models"}, nil
}

// ModelsResponseFromBytes converts the Anthropic models list to canonical ModelInfo entries. Anthropic returns
// `created_at` as an RFC3339 timestamp; it is converted to Unix seconds. `display_name` is surfaced under `meta`.
func (*AnthropicTranslator) ModelsResponseFromBytes(body []byte) ([]ModelInfo, error) {
	var wrapper struct {
		Data []struct {
			ID          string `json:"id"`
			Type        string `json:"type"`
			CreatedAt   string `json:"created_at"`
			DisplayName string `json:"display_name"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &wrapper); err != nil {
		return nil, fmt.Errorf("parse models response: %w", err)
	}
	out := make([]ModelInfo, 0, len(wrapper.Data))
	for _, d := range wrapper.Data {
		mi := ModelInfo{ID: d.ID, Object: "model", OwnedBy: "anthropic"}
		if d.CreatedAt != "" {
			if t, err := time.Parse(time.RFC3339, d.CreatedAt); err == nil {
				mi.Created = t.Unix()
			}
		}
		if d.DisplayName != "" {
			if meta, err := json.Marshal(map[string]string{"display_name": d.DisplayName}); err == nil {
				mi.Meta = meta
			}
		}
		out = append(out, mi)
	}
	return out, nil
}

func anthropicFinishReason(reason string) string {
	switch reason {
	case "end_turn", "stop_sequence":
		return "stop"
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	default:
		return reason
	}
}

// decodeStringOrArray unmarshals raw as either a JSON string or a JSON array of strings, returning a normalized
// []string. An empty/null raw yields (nil, nil). A malformed value that matches neither shape yields an error.
func decodeStringOrArray(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return []string{single}, nil
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err != nil {
		return nil, fmt.Errorf("expected string or []string: %w", err)
	}
	return arr, nil
}

// messageContentToText extracts plain text from the OpenAI content union (either a JSON string or an array of {type,
// text} parts).
func messageContentToText(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", fmt.Errorf("decode message content: %w", err)
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Type == "text" {
			b.WriteString(p.Text)
		}
	}
	return b.String(), nil
}

type anthropicStreamReader struct {
	body                io.ReadCloser
	sse                 *SSEScanner
	id                  string
	model               string
	created             int64
	idxMap              map[int]string
	toolIndex           map[int]int
	nextTool            int
	thinking            []anthropicPart
	curThinking         *anthropicPart
	inputTokens         int
	outputTokens        int
	cacheReadTokens     int
	cacheCreationTokens int
}

func (r *anthropicStreamReader) Close() error { return r.body.Close() }

func (r *anthropicStreamReader) Next() ([][]byte, bool, error) {
	if r.idxMap == nil {
		r.idxMap = make(map[int]string)
	}
	if r.toolIndex == nil {
		r.toolIndex = make(map[int]int)
	}
	for {
		ev, err := r.sse.Next()
		if err == io.EOF {
			return r.finalChunks()
		}
		if err != nil {
			return nil, false, err
		}
		if ev == nil || len(ev.Data) == 0 {
			continue
		}
		data := bytes.TrimSpace(ev.Data)
		chunk, emit, done, err := r.handleEvent(ev.Event, data)
		if err != nil {
			return nil, false, err
		}
		if done {
			return r.finalChunks()
		}
		if !emit {
			continue
		}
		out, err := json.Marshal(chunk)
		if err != nil {
			return nil, false, fmt.Errorf("marshal chat stream chunk: %w", err)
		}
		return [][]byte{out}, false, nil
	}
}

// finalChunks emits a canonical usage-only ChatStreamChunk (choices empty, usage populated) if any token counts were
// captured during the stream, then signals done. When no usage was observed (unusual for Anthropic), it just signals
// done with no chunks.
func (r *anthropicStreamReader) finalChunks() ([][]byte, bool, error) {
	if r.inputTokens == 0 && r.outputTokens == 0 && r.cacheReadTokens == 0 && r.cacheCreationTokens == 0 {
		return nil, true, nil
	}
	chunk := ChatStreamChunk{
		ID:      r.id,
		Object:  "chat.completion.chunk",
		Created: r.created,
		Model:   r.model,
		Choices: []ChatStreamChoice{},
		Usage: anthropicUsage{
			InputTokens:              r.inputTokens,
			OutputTokens:             r.outputTokens,
			CacheReadInputTokens:     r.cacheReadTokens,
			CacheCreationInputTokens: r.cacheCreationTokens,
		}.canonical(),
	}
	out, err := json.Marshal(chunk)
	if err != nil {
		return nil, false, fmt.Errorf("marshal usage stream chunk: %w", err)
	}
	return [][]byte{out}, true, nil
}

func (r *anthropicStreamReader) handleEvent(event string, data []byte) (ChatStreamChunk, bool, bool, error) {
	switch event {
	case "message_start":
		var m struct {
			Message struct {
				ID    string         `json:"id"`
				Model string         `json:"model"`
				Usage anthropicUsage `json:"usage"`
			} `json:"message"`
		}
		if err := json.Unmarshal(data, &m); err != nil {
			return ChatStreamChunk{}, false, false, err
		}
		r.id = m.Message.ID
		r.model = m.Message.Model
		r.noteUsage(m.Message.Usage)
		return r.baseChunk(Delta{Role: "assistant"}, ""), true, false, nil

	case "content_block_start":
		var b struct {
			Index        int           `json:"index"`
			ContentBlock anthropicPart `json:"content_block"`
		}
		if err := json.Unmarshal(data, &b); err != nil {
			return ChatStreamChunk{}, false, false, err
		}
		r.idxMap[b.Index] = b.ContentBlock.Type
		switch b.ContentBlock.Type {
		case "thinking":
			r.curThinking = &anthropicPart{Type: "thinking", Thinking: b.ContentBlock.Thinking, Signature: b.ContentBlock.Signature}
			return ChatStreamChunk{}, false, false, nil
		case "redacted_thinking":
			r.thinking = append(r.thinking, anthropicPart{Type: "redacted_thinking", Data: b.ContentBlock.Data})
			return ChatStreamChunk{}, false, false, nil
		case "tool_use":
			idx := r.nextTool
			r.toolIndex[b.Index] = idx
			r.nextTool++
			id := b.ContentBlock.ID
			if id == "" {
				id = toolCallID(idx)
			}
			raw, err := marshalToolCalls([]canonicalToolCall{{
				Index: idx, HasIndex: true, ID: id, Name: b.ContentBlock.Name,
			}})
			if err != nil {
				return ChatStreamChunk{}, false, false, err
			}
			return r.baseChunk(Delta{ToolCalls: raw}, ""), true, false, nil
		default:
			return ChatStreamChunk{}, false, false, nil
		}

	case "content_block_delta":
		var b struct {
			Index int `json:"index"`
			Delta struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				Thinking    string `json:"thinking"`
				PartialJSON string `json:"partial_json"`
				Signature   string `json:"signature"`
			} `json:"delta"`
		}
		if err := json.Unmarshal(data, &b); err != nil {
			return ChatStreamChunk{}, false, false, err
		}
		delta := Delta{}
		switch b.Delta.Type {
		case "text_delta":
			delta.Content = b.Delta.Text
		case "thinking_delta":
			if r.curThinking == nil {
				r.curThinking = &anthropicPart{Type: "thinking"}
			}
			r.curThinking.Thinking += b.Delta.Thinking
			delta.ReasoningContent = b.Delta.Thinking
		case "signature_delta":
			if r.curThinking == nil {
				r.curThinking = &anthropicPart{Type: "thinking"}
			}
			r.curThinking.Signature += b.Delta.Signature
			return ChatStreamChunk{}, false, false, nil
		case "input_json_delta":
			idx, ok := r.toolIndex[b.Index]
			if !ok {
				idx = r.nextTool
				r.toolIndex[b.Index] = idx
				r.nextTool++
			}
			raw, err := marshalToolCalls([]canonicalToolCall{{
				Index: idx, HasIndex: true, Arguments: b.Delta.PartialJSON,
			}})
			if err != nil {
				return ChatStreamChunk{}, false, false, err
			}
			delta.ToolCalls = raw
		default:
			return ChatStreamChunk{}, false, false, nil
		}
		return r.baseChunk(delta, ""), true, false, nil

	case "content_block_stop":
		r.flushThinking()
		return ChatStreamChunk{}, false, false, nil

	case "message_delta":
		var m struct {
			Delta struct {
				StopReason string `json:"stop_reason"`
			} `json:"delta"`
			Usage anthropicUsage `json:"usage"`
		}
		if err := json.Unmarshal(data, &m); err != nil {
			return ChatStreamChunk{}, false, false, err
		}
		r.noteUsage(m.Usage)
		if m.Delta.StopReason == "" && r.nextTool == 0 && len(r.thinking) == 0 {
			return ChatStreamChunk{}, false, false, nil
		}
		r.flushThinking()
		finish := anthropicFinishReason(m.Delta.StopReason)
		if r.nextTool > 0 {
			finish = "tool_calls"
		}
		return r.baseChunk(Delta{ProviderState: anthropicProviderState(r.thinking)}, finish), true, false, nil

	case "message_stop":
		return ChatStreamChunk{}, false, true, nil

	default:
		return ChatStreamChunk{}, false, false, nil
	}
}

func (r *anthropicStreamReader) noteUsage(u anthropicUsage) {
	if u.InputTokens > 0 {
		r.inputTokens = u.InputTokens
	}
	if u.OutputTokens > 0 {
		r.outputTokens = u.OutputTokens
	}
	if u.CacheReadInputTokens > 0 {
		r.cacheReadTokens = u.CacheReadInputTokens
	}
	if u.CacheCreationInputTokens > 0 {
		r.cacheCreationTokens = u.CacheCreationInputTokens
	}
}

func (r *anthropicStreamReader) baseChunk(d Delta, finish string) ChatStreamChunk {
	return ChatStreamChunk{
		ID:      r.id,
		Object:  "chat.completion.chunk",
		Created: r.created,
		Model:   r.model,
		Choices: []ChatStreamChoice{{
			Index:        0,
			Delta:        d,
			FinishReason: finish,
		}},
	}
}

func (r *anthropicStreamReader) flushThinking() {
	if r.curThinking == nil {
		return
	}
	if r.curThinking.Signature != "" {
		r.thinking = append(r.thinking, *r.curThinking)
	}
	r.curThinking = nil
}

func anthropicTools(raw json.RawMessage) ([]anthropicTool, error) {
	defs, err := parseOpenAITools(raw)
	if err != nil {
		return nil, err
	}
	if len(defs) == 0 {
		return nil, nil
	}
	out := make([]anthropicTool, len(defs))
	for i, def := range defs {
		out[i] = anthropicTool{Name: def.Name, Description: def.Description, InputSchema: def.Parameters}
	}
	return out, nil
}

func anthropicChoice(raw json.RawMessage) (*anthropicToolChoice, error) {
	choice, ok, err := parseToolChoice(raw)
	if err != nil || !ok {
		return nil, err
	}
	switch choice.Kind {
	case "auto":
		return &anthropicToolChoice{Type: "auto"}, nil
	case "none":
		return &anthropicToolChoice{Type: "none"}, nil
	case "required":
		return &anthropicToolChoice{Type: "any"}, nil
	default:
		return &anthropicToolChoice{Type: "tool", Name: choice.Name}, nil
	}
}

func appendAnthropicMessages(a *anthropicRequest, messages []Message) error {
	for _, m := range messages {
		text, err := messageContentToText(m.Content)
		if err != nil && m.Role != "tool" {
			return err
		}
		switch m.Role {
		case "system":
			if a.System != "" {
				a.System += "\n\n"
			}
			a.System += text
		case "user":
			content, err := anthropicUserParts(m.Content)
			if err != nil {
				return err
			}
			a.Messages = append(a.Messages, anthropicMessage{Role: "user", Content: content})
		case "assistant":
			parts, err := anthropicPartsFromMessage(m)
			if err != nil {
				return err
			}
			a.Messages = append(a.Messages, anthropicMessage{Role: "assistant", Content: parts})
		case "tool":
			result, err := toolResultText(m.Content)
			if err != nil {
				return err
			}
			content, err := json.Marshal(result)
			if err != nil {
				return err
			}
			part := anthropicPart{Type: "tool_result", ToolUseID: m.ToolCallID, Content: content}
			if n := len(a.Messages); n > 0 && anthropicToolResultMessage(a.Messages[n-1]) {
				a.Messages[n-1].Content = append(a.Messages[n-1].Content, part)
				continue
			}
			a.Messages = append(a.Messages, anthropicMessage{Role: "user", Content: []anthropicPart{part}})
		}
	}
	return nil
}

// anthropicImageTypes are the image media types the Messages API accepts.
var anthropicImageTypes = map[string]bool{"image/jpeg": true, "image/png": true, "image/gif": true, "image/webp": true}

// anthropicUserParts keeps the order of text and images. Empty text blocks are dropped because Anthropic rejects them,
// unless the message would otherwise be empty.
func anthropicUserParts(raw json.RawMessage) ([]anthropicPart, error) {
	parts, err := messageContentParts(raw)
	if err != nil {
		return nil, err
	}
	var out []anthropicPart
	for _, p := range parts {
		if p.Media == nil {
			if p.Text != "" {
				out = append(out, anthropicPart{Type: "text", Text: p.Text})
			}
			continue
		}
		if p.Media.Kind != "image" {
			return nil, unsupportedMedia("anthropic", p.Media)
		}
		if p.Media.URL != "" {
			out = append(out, anthropicPart{Type: "image", Source: &anthropicSource{Type: "url", URL: p.Media.URL}})
			continue
		}
		if !anthropicImageTypes[p.Media.MimeType] {
			return nil, fmt.Errorf("%w: anthropic does not accept %s images", ErrUnsupportedContent, p.Media.MimeType)
		}
		out = append(out, anthropicPart{Type: "image", Source: &anthropicSource{Type: "base64", MediaType: p.Media.MimeType, Data: p.Media.Data}})
	}
	if len(out) == 0 {
		out = []anthropicPart{{Type: "text", Text: partsText(parts)}}
	}
	return out, nil
}

func anthropicToolResultMessage(m anthropicMessage) bool {
	if m.Role != "user" || len(m.Content) == 0 {
		return false
	}
	for _, p := range m.Content {
		if p.Type != "tool_result" {
			return false
		}
	}
	return true
}

func anthropicPartsFromMessage(m Message) ([]anthropicPart, error) {
	var parts []anthropicPart
	if blocks := anthropicThinkingFromState(m.ProviderState); len(blocks) > 0 {
		parts = append(parts, blocks...)
	}
	text, err := messageContentToText(m.Content)
	if err != nil {
		return nil, err
	}
	calls, err := parseOpenAIToolCalls(m.ToolCalls)
	if err != nil {
		return nil, err
	}
	if text != "" || (len(parts) == 0 && len(calls) == 0) {
		parts = append(parts, anthropicPart{Type: "text", Text: text})
	}
	for i, call := range calls {
		input, err := argumentsAsObject(call.Arguments)
		if err != nil {
			return nil, err
		}
		id := call.ID
		if id == "" {
			id = toolCallID(i)
		}
		parts = append(parts, anthropicPart{Type: "tool_use", ID: id, Name: call.Name, Input: input})
	}
	return parts, nil
}

func anthropicThinkingFromState(raw json.RawMessage) []anthropicPart {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var st struct {
		Thinking []anthropicPart `json:"thinking"`
	}
	if err := json.Unmarshal(raw, &st); err != nil {
		return nil
	}
	out := make([]anthropicPart, 0, len(st.Thinking))
	for _, p := range st.Thinking {
		switch p.Type {
		case "thinking", "redacted_thinking":
			out = append(out, p)
		}
	}
	return out
}

// anthropicAssistant splits Anthropic content blocks into canonical text, reasoning, tool calls, and signed thinking state.
func anthropicAssistant(content []anthropicPart) (text, thinking string, calls []canonicalToolCall, state json.RawMessage) {
	var signed []anthropicPart
	var buf, thought strings.Builder
	for _, p := range content {
		switch p.Type {
		case "text":
			buf.WriteString(p.Text)
		case "thinking":
			thought.WriteString(p.Thinking)
			if p.Signature != "" {
				signed = append(signed, anthropicPart{Type: "thinking", Thinking: p.Thinking, Signature: p.Signature})
			}
		case "redacted_thinking":
			signed = append(signed, anthropicPart{Type: "redacted_thinking", Data: p.Data})
		case "tool_use":
			args := "{}"
			if len(p.Input) > 0 && string(p.Input) != "null" {
				args = string(p.Input)
			}
			id := p.ID
			if id == "" {
				id = toolCallID(len(calls))
			}
			calls = append(calls, canonicalToolCall{ID: id, Name: p.Name, Arguments: args})
		}
	}
	return buf.String(), thought.String(), calls, anthropicProviderState(signed)
}

func anthropicProviderState(blocks []anthropicPart) json.RawMessage {
	if len(blocks) == 0 {
		return nil
	}
	b, err := json.Marshal(struct {
		Thinking []anthropicPart `json:"thinking"`
	}{blocks})
	if err != nil {
		return nil
	}
	return b
}
