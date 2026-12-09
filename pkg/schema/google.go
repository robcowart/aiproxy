package schema

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// GoogleTranslator converts between OpenAI chat/embeddings shape and the Google Generative Language (Gemini) API.
// Rerank is not supported.
type GoogleTranslator struct{}

// Name implements Translator.
func (*GoogleTranslator) Name() string { return "google" }

// HealthPath returns the Gemini /v1beta/models listing as a liveness probe.
func (*GoogleTranslator) HealthPath() string { return "/v1beta/models" }

type geminiFunctionCall struct {
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

type geminiFunctionResponse struct {
	Name     string          `json:"name"`
	Response json.RawMessage `json:"response"`
}

type geminiPart struct {
	Text             string                  `json:"text,omitempty"`
	Thought          bool                    `json:"thought,omitempty"`
	ThoughtSignature string                  `json:"thoughtSignature,omitempty"`
	FunctionCall     *geminiFunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *geminiFunctionResponse `json:"functionResponse,omitempty"`
	InlineData       *geminiBlob             `json:"inlineData,omitempty"`
}

type geminiBlob struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiGenerationConfig struct {
	Temperature     *float64 `json:"temperature,omitempty"`
	TopP            *float64 `json:"topP,omitempty"`
	MaxOutputTokens *int     `json:"maxOutputTokens,omitempty"`
	StopSequences   []string `json:"stopSequences,omitempty"`

	ThinkingConfig *geminiThinkingConfig `json:"thinkingConfig,omitempty"`
}

// geminiThinkingConfig sets the thinking budget. 0 turns thinking off and -1 lets the model choose.
type geminiThinkingConfig struct {
	ThinkingBudget  *int `json:"thinkingBudget,omitempty"`
	IncludeThoughts bool `json:"includeThoughts,omitempty"`
}

// geminiEffortBudgets follow the Gemini OpenAI compatibility layer for low, medium and high.
var geminiEffortBudgets = map[string]int{"minimal": 512, "low": 1024, "medium": 8192, "high": 24576, "xhigh": 32768}

func geminiThinking(p reasoningPlan) *geminiThinkingConfig {
	if !p.set {
		return nil
	}
	budget := -1
	switch {
	case p.off:
		budget = 0
	case p.budget > 0:
		budget = p.budget
	case p.effort != "":
		if b, ok := geminiEffortBudgets[p.effort]; ok {
			budget = b
		}
	}
	return &geminiThinkingConfig{ThinkingBudget: &budget, IncludeThoughts: p.on() && !p.exclude}
}

type geminiFunctionDecl struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type geminiTool struct {
	FunctionDeclarations []geminiFunctionDecl `json:"functionDeclarations"`
}

type geminiToolConfig struct {
	FunctionCallingConfig geminiFunctionCallingConfig `json:"functionCallingConfig"`
}

type geminiFunctionCallingConfig struct {
	Mode                 string   `json:"mode"`
	AllowedFunctionNames []string `json:"allowedFunctionNames,omitempty"`
}

type geminiRequest struct {
	Contents          []geminiContent         `json:"contents"`
	SystemInstruction *geminiContent          `json:"systemInstruction,omitempty"`
	GenerationConfig  *geminiGenerationConfig `json:"generationConfig,omitempty"`
	Tools             []geminiTool            `json:"tools,omitempty"`
	ToolConfig        *geminiToolConfig       `json:"toolConfig,omitempty"`
}

type geminiResponseCandidate struct {
	Content      geminiContent `json:"content"`
	FinishReason string        `json:"finishReason"`
	Index        int           `json:"index"`
}

type geminiUsageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	TotalTokenCount         int `json:"totalTokenCount"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount"`
}

// canonical maps Gemini usage onto the OpenAI usage object. thoughtsTokenCount becomes reasoning_tokens and
// cachedContentTokenCount becomes cached_tokens.
func (u geminiUsageMetadata) canonical() *Usage {
	total := u.TotalTokenCount
	if total == 0 {
		total = u.PromptTokenCount + u.CandidatesTokenCount
	}
	return &Usage{
		PromptTokens:            u.PromptTokenCount,
		CompletionTokens:        u.CandidatesTokenCount,
		TotalTokens:             total,
		PromptTokensDetails:     cachedTokensJSON(u.CachedContentTokenCount),
		CompletionTokensDetails: reasoningTokensJSON(u.ThoughtsTokenCount),
	}
}

type geminiResponse struct {
	Candidates    []geminiResponseCandidate `json:"candidates"`
	UsageMetadata geminiUsageMetadata       `json:"usageMetadata"`
	ModelVersion  string                    `json:"modelVersion"`
}

// ChatBackendRequest translates a canonical chat request to Gemini.
func (*GoogleTranslator) ChatBackendRequest(req *ChatRequest) (*BackendRequest, error) {
	gr := geminiRequest{GenerationConfig: &geminiGenerationConfig{
		Temperature:    req.Temperature,
		TopP:           req.TopP,
		ThinkingConfig: geminiThinking(req.reasoningPlan()),
	}}
	if req.MaxTokens != nil {
		gr.GenerationConfig.MaxOutputTokens = req.MaxTokens
	} else if req.MaxCompletionTok != nil {
		gr.GenerationConfig.MaxOutputTokens = req.MaxCompletionTok
	}
	if stops, err := decodeStringOrArray(req.Stop); err == nil {
		gr.GenerationConfig.StopSequences = stops
	}
	tools, err := geminiTools(req.Tools)
	if err != nil {
		return nil, err
	}
	gr.Tools = tools
	cfg, err := geminiCallingConfig(req.ToolChoice)
	if err != nil {
		return nil, err
	}
	gr.ToolConfig = cfg
	names := map[string]string{}
	for _, m := range req.Messages {
		switch m.Role {
		case "system":
			text, err := messageContentToText(m.Content)
			if err != nil {
				return nil, err
			}
			if gr.SystemInstruction == nil {
				gr.SystemInstruction = &geminiContent{Parts: []geminiPart{{Text: text}}}
			} else {
				gr.SystemInstruction.Parts = append(gr.SystemInstruction.Parts, geminiPart{Text: text})
			}
		case "user":
			parts, err := geminiUserParts(m.Content)
			if err != nil {
				return nil, err
			}
			gr.Contents = append(gr.Contents, geminiContent{Role: "user", Parts: parts})
		case "assistant":
			parts, err := geminiModelParts(m)
			if err != nil {
				return nil, err
			}
			gr.Contents = append(gr.Contents, geminiContent{Role: "model", Parts: parts})
			if err := rememberToolNames(m, names); err != nil {
				return nil, err
			}
		case "tool":
			part, err := geminiToolResultPart(m, names)
			if err != nil {
				return nil, err
			}
			appendGeminiToolResult(&gr.Contents, part)
		}
	}
	body, err := json.Marshal(gr)
	if err != nil {
		return nil, fmt.Errorf("marshal gemini request: %w", err)
	}
	method := "generateContent"
	path := fmt.Sprintf("/v1beta/models/%s:%s", url.PathEscape(req.Model), method)
	if req.Stream {
		path = fmt.Sprintf("/v1beta/models/%s:streamGenerateContent?alt=sse", url.PathEscape(req.Model))
	}
	return &BackendRequest{
		Method: http.MethodPost,
		Path:   path,
		Body:   body,
	}, nil
}

// ChatResponseFromBytes parses a Gemini non-stream response.
func (*GoogleTranslator) ChatResponseFromBytes(body []byte) (*ChatResponse, error) {
	var g geminiResponse
	if err := json.Unmarshal(body, &g); err != nil {
		return nil, fmt.Errorf("parse gemini response: %w", err)
	}
	resp := &ChatResponse{
		ID:      "gemini-" + strings.TrimSpace(g.ModelVersion),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   g.ModelVersion,
		Usage:   g.UsageMetadata.canonical(),
	}
	for i, c := range g.Candidates {
		msg, finish := geminiAssistant(c)
		resp.Choices = append(resp.Choices, ChatChoice{
			Index:        i,
			Message:      msg,
			FinishReason: finish,
		})
	}
	return resp, nil
}

// NewChatStreamReader parses Gemini SSE streaming events.
func (*GoogleTranslator) NewChatStreamReader(body io.ReadCloser) (StreamReader, error) {
	return &googleStreamReader{body: body, sse: NewSSEScanner(body), created: time.Now().Unix()}, nil
}

// EmbeddingsBackendRequest translates to Gemini's :embedContent endpoint.
func (*GoogleTranslator) EmbeddingsBackendRequest(req *EmbeddingsRequest) (*BackendRequest, error) {
	inputs, err := decodeStringOrArray(req.Input)
	if err != nil {
		return nil, fmt.Errorf("embeddings input: %w", err)
	}
	type contentReq struct {
		Content geminiContent `json:"content"`
	}
	type batchReq struct {
		Requests []contentReq `json:"requests"`
	}
	br := batchReq{}
	for _, in := range inputs {
		br.Requests = append(br.Requests, contentReq{
			Content: geminiContent{Parts: []geminiPart{{Text: in}}},
		})
	}
	body, err := json.Marshal(br)
	if err != nil {
		return nil, fmt.Errorf("marshal gemini embeddings request: %w", err)
	}
	return &BackendRequest{
		Method: http.MethodPost,
		Path:   fmt.Sprintf("/v1beta/models/%s:batchEmbedContents", url.PathEscape(req.Model)),
		Body:   body,
	}, nil
}

// EmbeddingsResponseFromBytes parses Gemini batchEmbedContents response.
func (*GoogleTranslator) EmbeddingsResponseFromBytes(body []byte) (*EmbeddingsResponse, error) {
	var g struct {
		Embeddings []struct {
			Values []float64 `json:"values"`
		} `json:"embeddings"`
	}
	if err := json.Unmarshal(body, &g); err != nil {
		return nil, fmt.Errorf("parse gemini embeddings response: %w", err)
	}
	resp := &EmbeddingsResponse{Object: "list"}
	for i, e := range g.Embeddings {
		v, _ := json.Marshal(e.Values)
		resp.Data = append(resp.Data, EmbeddingItem{
			Object:    "embedding",
			Index:     i,
			Embedding: v,
		})
	}
	return resp, nil
}

// RerankBackendRequest returns ErrUnsupportedEndpoint.
func (*GoogleTranslator) RerankBackendRequest(*RerankRequest) (*BackendRequest, error) {
	return nil, ErrUnsupportedEndpoint
}

// RerankResponseFromBytes returns ErrUnsupportedEndpoint.
func (*GoogleTranslator) RerankResponseFromBytes([]byte) (*RerankResponse, error) {
	return nil, ErrUnsupportedEndpoint
}

// ModelsBackendRequest prepares a GET /v1beta/models against the Gemini API.
func (*GoogleTranslator) ModelsBackendRequest() (*BackendRequest, error) {
	return &BackendRequest{Method: http.MethodGet, Path: "/v1beta/models"}, nil
}

// ModelsResponseFromBytes converts the Gemini models list. The Gemini `name` field (e.g., "models/gemini-1.5-pro") is
// stripped of its "models/" prefix to form the canonical id; the full raw entry is preserved under Meta so
// provider-specific fields (version, displayName, inputTokenLimit, supportedGenerationMethods, ...) are not lost. The
// token limits and sampling defaults also fill the normalized fields.
func (*GoogleTranslator) ModelsResponseFromBytes(body []byte) ([]ModelInfo, error) {
	var wrapper struct {
		Models []json.RawMessage `json:"models"`
	}
	if err := json.Unmarshal(body, &wrapper); err != nil {
		return nil, fmt.Errorf("parse models response: %w", err)
	}
	out := make([]ModelInfo, 0, len(wrapper.Models))
	for _, raw := range wrapper.Models {
		var fields struct {
			Name             string   `json:"name"`
			InputTokenLimit  int      `json:"inputTokenLimit"`
			OutputTokenLimit int      `json:"outputTokenLimit"`
			Temperature      *float64 `json:"temperature"`
			TopP             *float64 `json:"topP"`
			TopK             *int     `json:"topK"`
		}
		if err := json.Unmarshal(raw, &fields); err != nil {
			continue
		}
		id := strings.TrimPrefix(fields.Name, "models/")
		if id == "" {
			continue
		}
		mi := ModelInfo{ID: id, Object: "model", OwnedBy: "google", ContextLength: fields.InputTokenLimit, Meta: raw}
		if fields.OutputTokenLimit > 0 {
			mi.TopProvider = &ModelTopProvider{MaxCompletionTokens: fields.OutputTokenLimit}
		}
		if fields.Temperature != nil {
			setDefaultParam(&mi, "temperature", *fields.Temperature)
		}
		if fields.TopP != nil {
			setDefaultParam(&mi, "top_p", *fields.TopP)
		}
		if fields.TopK != nil {
			setDefaultParam(&mi, "top_k", *fields.TopK)
		}
		out = append(out, mi)
	}
	return out, nil
}

func geminiTools(raw json.RawMessage) ([]geminiTool, error) {
	defs, err := parseOpenAITools(raw)
	if err != nil {
		return nil, err
	}
	if len(defs) == 0 {
		return nil, nil
	}
	decls := make([]geminiFunctionDecl, len(defs))
	for i, def := range defs {
		decls[i] = geminiFunctionDecl{Name: def.Name, Description: def.Description, Parameters: def.Parameters}
	}
	return []geminiTool{{FunctionDeclarations: decls}}, nil
}

func geminiCallingConfig(raw json.RawMessage) (*geminiToolConfig, error) {
	choice, ok, err := parseToolChoice(raw)
	if err != nil || !ok {
		return nil, err
	}
	cfg := &geminiToolConfig{}
	switch choice.Kind {
	case "auto":
		cfg.FunctionCallingConfig.Mode = "AUTO"
	case "none":
		cfg.FunctionCallingConfig.Mode = "NONE"
	case "required":
		cfg.FunctionCallingConfig.Mode = "ANY"
	default:
		cfg.FunctionCallingConfig.Mode = "ANY"
		cfg.FunctionCallingConfig.AllowedFunctionNames = []string{choice.Name}
	}
	return cfg, nil
}

// geminiUserParts keeps the order of text and media. Images, audio, and video go inline; Gemini cannot fetch an
// arbitrary http(s) image URL.
func geminiUserParts(raw json.RawMessage) ([]geminiPart, error) {
	parts, err := messageContentParts(raw)
	if err != nil {
		return nil, err
	}
	var out []geminiPart
	for _, p := range parts {
		if p.Media == nil {
			if p.Text != "" {
				out = append(out, geminiPart{Text: p.Text})
			}
			continue
		}
		if p.Media.URL != "" {
			return nil, unsupportedMedia("google", p.Media)
		}
		out = append(out, geminiPart{InlineData: &geminiBlob{MimeType: p.Media.MimeType, Data: p.Media.Data}})
	}
	if len(out) == 0 {
		out = []geminiPart{{Text: partsText(parts)}}
	}
	return out, nil
}

func geminiModelParts(m Message) ([]geminiPart, error) {
	st := decodeGoogleState(m.ProviderState)
	var parts []geminiPart
	if st.ThoughtSignature != "" {
		parts = append(parts, geminiPart{Text: st.Thought, Thought: true, ThoughtSignature: st.ThoughtSignature})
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
		parts = append(parts, geminiPart{Text: text})
	}
	for i, call := range calls {
		args, err := argumentsAsObject(call.Arguments)
		if err != nil {
			return nil, err
		}
		part := geminiPart{FunctionCall: &geminiFunctionCall{Name: call.Name, Args: args}}
		if i < len(st.Signatures) {
			part.ThoughtSignature = st.Signatures[i]
		}
		parts = append(parts, part)
	}
	return parts, nil
}

func geminiToolResultPart(m Message, names map[string]string) (geminiPart, error) {
	name := m.Name
	if name == "" {
		name = names[m.ToolCallID]
	}
	if name == "" {
		return geminiPart{}, fmt.Errorf("tool result %q: function name not found", m.ToolCallID)
	}
	resp, err := toolResultJSON(m.Content)
	if err != nil {
		return geminiPart{}, err
	}
	return geminiPart{FunctionResponse: &geminiFunctionResponse{Name: name, Response: resp}}, nil
}

func appendGeminiToolResult(contents *[]geminiContent, part geminiPart) {
	if n := len(*contents); n > 0 {
		last := &(*contents)[n-1]
		if last.Role == "user" && len(last.Parts) > 0 && last.Parts[0].FunctionResponse != nil {
			last.Parts = append(last.Parts, part)
			return
		}
	}
	*contents = append(*contents, geminiContent{Role: "user", Parts: []geminiPart{part}})
}

type googleState struct {
	Signatures       []string `json:"signatures,omitempty"`
	Thought          string   `json:"thought,omitempty"`
	ThoughtSignature string   `json:"thought_signature,omitempty"`
}

func decodeGoogleState(raw json.RawMessage) googleState {
	var st googleState
	if len(raw) == 0 || string(raw) == "null" {
		return st
	}
	_ = json.Unmarshal(raw, &st)
	return st
}

func googleProviderState(sigs []string, thought, thoughtSig string) json.RawMessage {
	st := googleState{Signatures: sigs, ThoughtSignature: thoughtSig}
	if thoughtSig != "" {
		st.Thought = thought
	}
	if st.ThoughtSignature == "" {
		signed := false
		for _, sig := range sigs {
			if sig != "" {
				signed = true
				break
			}
		}
		if !signed {
			return nil
		}
	}
	b, err := json.Marshal(st)
	if err != nil {
		return nil
	}
	return b
}

// geminiAssistant converts one Gemini candidate into a canonical assistant message.
// A candidate that contains a function call finishes as tool_calls even when Gemini reports STOP.
func geminiAssistant(c geminiResponseCandidate) (Message, string) {
	var text, thinking strings.Builder
	var calls []canonicalToolCall
	var sigs []string
	var thoughtSig string
	for _, p := range c.Content.Parts {
		switch {
		case p.FunctionCall != nil:
			args := "{}"
			if len(p.FunctionCall.Args) > 0 && string(p.FunctionCall.Args) != "null" {
				args = string(p.FunctionCall.Args)
			}
			calls = append(calls, canonicalToolCall{
				ID:        toolCallID(len(calls)),
				Name:      p.FunctionCall.Name,
				Arguments: args,
			})
			sigs = append(sigs, p.ThoughtSignature)
		case p.Thought:
			thinking.WriteString(p.Text)
			if p.ThoughtSignature != "" && thoughtSig == "" {
				thoughtSig = p.ThoughtSignature
			}
		default:
			text.WriteString(p.Text)
		}
	}
	contentBytes, _ := json.Marshal(text.String())
	toolCalls, _ := marshalToolCalls(calls)
	finish := geminiFinishReason(c.FinishReason)
	if len(calls) > 0 {
		finish = "tool_calls"
	}
	return Message{
		Role:             "assistant",
		Content:          contentBytes,
		ReasoningContent: thinking.String(),
		ToolCalls:        toolCalls,
		ProviderState:    googleProviderState(sigs, thinking.String(), thoughtSig),
	}, finish
}

func geminiFinishReason(reason string) string {
	switch reason {
	case "STOP":
		return "stop"
	case "MAX_TOKENS":
		return "length"
	case "SAFETY", "RECITATION", "OTHER":
		return "content_filter"
	default:
		return strings.ToLower(reason)
	}
}

type googleStreamReader struct {
	body             io.ReadCloser
	sse              *SSEScanner
	created          int64
	id               string
	model            string
	seenRole         bool
	sawCall          map[int]bool
	sigs             map[int][]string
	thought          map[int]string
	thoughtSig       map[int]string
	toolSeq          map[int]int
	promptTokens     int
	completionTokens int
	totalTokens      int
	thoughtsTokens   int
	cachedTokens     int
}

func (r *googleStreamReader) Close() error { return r.body.Close() }

func (r *googleStreamReader) ensureMaps() {
	if r.sawCall == nil {
		r.sawCall = map[int]bool{}
		r.sigs = map[int][]string{}
		r.thought = map[int]string{}
		r.thoughtSig = map[int]string{}
		r.toolSeq = map[int]int{}
	}
}

func (r *googleStreamReader) noteUsage(u geminiUsageMetadata) {
	if u.PromptTokenCount > 0 {
		r.promptTokens = u.PromptTokenCount
	}
	if u.CandidatesTokenCount > 0 {
		r.completionTokens = u.CandidatesTokenCount
	}
	if u.TotalTokenCount > 0 {
		r.totalTokens = u.TotalTokenCount
	}
	if u.ThoughtsTokenCount > 0 {
		r.thoughtsTokens = u.ThoughtsTokenCount
	}
	if u.CachedContentTokenCount > 0 {
		r.cachedTokens = u.CachedContentTokenCount
	}
}

func (r *googleStreamReader) Next() ([][]byte, bool, error) {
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
		if bytes.Equal(data, []byte("[DONE]")) {
			return r.finalChunks()
		}
		var g geminiResponse
		if err := json.Unmarshal(data, &g); err != nil {
			return nil, false, fmt.Errorf("parse gemini stream chunk: %w", err)
		}
		if r.model == "" {
			r.model = g.ModelVersion
			r.id = "gemini-" + strings.TrimSpace(g.ModelVersion)
		}
		r.noteUsage(g.UsageMetadata)
		r.ensureMaps()
		var chunks [][]byte
		if !r.seenRole {
			r.seenRole = true
			role := ChatStreamChunk{
				ID: r.id, Object: "chat.completion.chunk", Created: r.created, Model: r.model,
				Choices: []ChatStreamChoice{{Index: 0, Delta: Delta{Role: "assistant"}}},
			}
			b, _ := json.Marshal(role)
			chunks = append(chunks, b)
		}
		for _, c := range g.Candidates {
			for _, p := range c.Content.Parts {
				d := Delta{}
				switch {
				case p.FunctionCall != nil:
					r.sawCall[c.Index] = true
					idx := r.toolSeq[c.Index]
					r.toolSeq[c.Index] = idx + 1
					r.sigs[c.Index] = append(r.sigs[c.Index], p.ThoughtSignature)
					args := "{}"
					if len(p.FunctionCall.Args) > 0 && string(p.FunctionCall.Args) != "null" {
						args = string(p.FunctionCall.Args)
					}
					raw, err := marshalToolCalls([]canonicalToolCall{{
						Index: idx, HasIndex: true, ID: toolCallID(idx), Name: p.FunctionCall.Name, Arguments: args,
					}})
					if err != nil {
						return nil, false, err
					}
					d.ToolCalls = raw
				case p.Thought:
					r.thought[c.Index] += p.Text
					if p.ThoughtSignature != "" {
						r.thoughtSig[c.Index] = p.ThoughtSignature
					}
					d.ReasoningContent = p.Text
				default:
					d.Content = p.Text
				}
				if d.Content == "" && d.ReasoningContent == "" && len(d.ToolCalls) == 0 {
					continue
				}
				chunk := ChatStreamChunk{
					ID: r.id, Object: "chat.completion.chunk", Created: r.created, Model: r.model,
					Choices: []ChatStreamChoice{{Index: c.Index, Delta: d}},
				}
				b, _ := json.Marshal(chunk)
				chunks = append(chunks, b)
			}
			if c.FinishReason != "" {
				reason := geminiFinishReason(c.FinishReason)
				if r.sawCall[c.Index] {
					reason = "tool_calls"
				}
				chunk := ChatStreamChunk{
					ID: r.id, Object: "chat.completion.chunk", Created: r.created, Model: r.model,
					Choices: []ChatStreamChoice{{
						Index:        c.Index,
						Delta:        Delta{ProviderState: googleProviderState(r.sigs[c.Index], r.thought[c.Index], r.thoughtSig[c.Index])},
						FinishReason: reason,
					}},
				}
				b, _ := json.Marshal(chunk)
				chunks = append(chunks, b)
			}
		}
		if len(chunks) == 0 {
			continue
		}
		return chunks, false, nil
	}
}

// finalChunks emits a canonical usage-only ChatStreamChunk (choices empty, usage populated) if any token counts were
// captured during the stream, then signals done.
func (r *googleStreamReader) finalChunks() ([][]byte, bool, error) {
	if r.promptTokens == 0 && r.completionTokens == 0 && r.totalTokens == 0 && r.thoughtsTokens == 0 && r.cachedTokens == 0 {
		return nil, true, nil
	}
	chunk := ChatStreamChunk{
		ID:      r.id,
		Object:  "chat.completion.chunk",
		Created: r.created,
		Model:   r.model,
		Choices: []ChatStreamChoice{},
		Usage: geminiUsageMetadata{
			PromptTokenCount:        r.promptTokens,
			CandidatesTokenCount:    r.completionTokens,
			TotalTokenCount:         r.totalTokens,
			ThoughtsTokenCount:      r.thoughtsTokens,
			CachedContentTokenCount: r.cachedTokens,
		}.canonical(),
	}
	out, err := json.Marshal(chunk)
	if err != nil {
		return nil, false, fmt.Errorf("marshal usage stream chunk: %w", err)
	}
	return [][]byte{out}, true, nil
}
