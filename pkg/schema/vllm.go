package schema

import (
	"encoding/json"
	"fmt"
	"io"
)

// VLLMTranslator is the OpenAI-compatible translator for vLLM. Chat responses are rewritten into the canonical
// shape: reasoning becomes reasoning_content, and usage plus metrics become a llama.cpp timings object.
type VLLMTranslator struct{ OpenAITranslator }

// Name implements Translator.
func (*VLLMTranslator) Name() string { return "vllm" }

// HealthPath returns the vLLM /health endpoint.
func (*VLLMTranslator) HealthPath() string { return "/health" }

// ChatBackendRequest maps the reasoning object to reasoning_effort, include_reasoning and thinking_token_budget.
// Turning thinking off sets the chat template switches that Qwen (enable_thinking) and DeepSeek (thinking) read.
func (t *VLLMTranslator) ChatBackendRequest(req *ChatRequest) (*BackendRequest, error) {
	if req.Reasoning == nil {
		return t.OpenAITranslator.ChatBackendRequest(req)
	}
	p := req.reasoningPlan()
	r := *req
	r.Reasoning = nil
	if p.off {
		r.ChatTemplateKwargs = mergeObject(r.ChatTemplateKwargs, map[string]any{"enable_thinking": false, "thinking": false})
	} else if r.ReasoningEffort == "" {
		r.ReasoningEffort = p.effort
	}
	if p.on() && p.budget > 0 {
		r.Extra = r.Extra.With("thinking_token_budget", p.budget)
	}
	if p.exclude && r.IncludeReasoning == nil {
		f := false
		r.IncludeReasoning = &f
	}
	return t.OpenAITranslator.ChatBackendRequest(&r)
}

// ChatResponseFromBytes parses a non-stream vLLM response into the canonical chat response.
func (*VLLMTranslator) ChatResponseFromBytes(body []byte) (*ChatResponse, error) {
	normalized, err := normalizeVLLMChat(body)
	if err != nil {
		return nil, err
	}
	var resp ChatResponse
	if err := json.Unmarshal(normalized, &resp); err != nil {
		return nil, fmt.Errorf("parse chat response: %w", err)
	}
	return &resp, nil
}

// NewChatStreamReader wraps a vLLM SSE response and rewrites each chunk before it is decoded.
func (*VLLMTranslator) NewChatStreamReader(body io.ReadCloser) (StreamReader, error) {
	return newOpenAIStreamReader(body, normalizeVLLMChat), nil
}

// normalizeVLLMChat rewrites one vLLM chat JSON value into the canonical shape.
// vLLM names chain-of-thought "reasoning" and reports durations in "metrics".
// A timings object already on the payload is left as the backend sent it.
func normalizeVLLMChat(data []byte) ([]byte, error) {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(data, &top); err != nil {
		return nil, fmt.Errorf("parse chat payload: %w", err)
	}
	if top == nil {
		return data, nil
	}
	if raw, ok := top["choices"]; ok && len(raw) > 0 && string(raw) != "null" {
		var choices []map[string]json.RawMessage
		if err := json.Unmarshal(raw, &choices); err != nil {
			return nil, fmt.Errorf("parse chat choices: %w", err)
		}
		for i := range choices {
			if err := normalizeChoicePart(choices[i], "message"); err != nil {
				return nil, err
			}
			if err := normalizeChoicePart(choices[i], "delta"); err != nil {
				return nil, err
			}
		}
		encoded, err := json.Marshal(choices)
		if err != nil {
			return nil, err
		}
		top["choices"] = encoded
	}
	if _, hasTimings := top["timings"]; !hasTimings {
		if raw, ok := top["metrics"]; ok && len(raw) > 0 && string(raw) != "null" {
			timings, err := timingsFromVLLM(top["usage"], raw)
			if err != nil {
				return nil, err
			}
			if len(timings) > 0 {
				top["timings"] = timings
			}
		}
	}
	delete(top, "metrics")
	out, err := json.Marshal(top)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// normalizeChoicePart copies delta/message.reasoning onto reasoning_content and drops a null content
// so the canonical string field can be decoded.
func normalizeChoicePart(choice map[string]json.RawMessage, key string) error {
	raw, ok := choice[key]
	if !ok || len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var part map[string]json.RawMessage
	if err := json.Unmarshal(raw, &part); err != nil {
		return fmt.Errorf("parse chat %s: %w", key, err)
	}
	if c, ok := part["content"]; ok && string(c) == "null" {
		delete(part, "content")
	}
	if !jsonStringPresent(part["reasoning_content"]) && jsonStringPresent(part["reasoning"]) {
		part["reasoning_content"] = part["reasoning"]
	}
	delete(part, "reasoning")
	encoded, err := json.Marshal(part)
	if err != nil {
		return err
	}
	choice[key] = encoded
	return nil
}

func jsonStringPresent(raw json.RawMessage) bool {
	if len(raw) == 0 || string(raw) == "null" || string(raw) == `""` {
		return false
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return false
	}
	return s != ""
}

type vllmUsageCounts struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type vllmMetrics struct {
	TimeToFirstTokenMs  float64 `json:"time_to_first_token_ms"`
	GenerationTimeMs    float64 `json:"generation_time_ms"`
	QueueTimeMs         float64 `json:"queue_time_ms"`
	MeanITLMs           float64 `json:"mean_itl_ms"`
	SpeculativeDecoding *struct {
		NumDraftTokens         int `json:"num_draft_tokens"`
		NumAcceptedDraftTokens int `json:"num_accepted_draft_tokens"`
	} `json:"speculative_decoding"`
}

// llamaTimings is the llama.cpp timings object. Rates are derived from the counts and durations.
// predicted_per_second is decode speed, not vLLM's tokens_per_second, which also includes time to first token.
type llamaTimings struct {
	CacheN              int     `json:"cache_n"`
	PromptN             int     `json:"prompt_n"`
	PromptMs            float64 `json:"prompt_ms"`
	PromptPerTokenMs    float64 `json:"prompt_per_token_ms,omitempty"`
	PromptPerSecond     float64 `json:"prompt_per_second,omitempty"`
	PredictedN          int     `json:"predicted_n"`
	PredictedMs         float64 `json:"predicted_ms"`
	PredictedPerTokenMs float64 `json:"predicted_per_token_ms,omitempty"`
	PredictedPerSecond  float64 `json:"predicted_per_second,omitempty"`
	DraftN              int     `json:"draft_n,omitempty"`
	DraftNAccepted      int     `json:"draft_n_accepted,omitempty"`
}

func timingsFromVLLM(usageRaw, metricsRaw json.RawMessage) (json.RawMessage, error) {
	var usage vllmUsageCounts
	if len(usageRaw) > 0 && string(usageRaw) != "null" {
		if err := json.Unmarshal(usageRaw, &usage); err != nil {
			return nil, fmt.Errorf("parse usage: %w", err)
		}
	}
	var metrics vllmMetrics
	if err := json.Unmarshal(metricsRaw, &metrics); err != nil {
		return nil, fmt.Errorf("parse metrics: %w", err)
	}
	promptMs := metrics.TimeToFirstTokenMs - metrics.QueueTimeMs
	if promptMs <= 0 {
		promptMs = metrics.TimeToFirstTokenMs
	}
	out := llamaTimings{
		PromptN:     usage.PromptTokens,
		PromptMs:    promptMs,
		PredictedN:  usage.CompletionTokens,
		PredictedMs: metrics.GenerationTimeMs,
	}
	if usage.PromptTokensDetails != nil {
		out.CacheN = usage.PromptTokensDetails.CachedTokens
	}
	if metrics.MeanITLMs > 0 {
		out.PredictedPerTokenMs = metrics.MeanITLMs
	}
	if metrics.SpeculativeDecoding != nil && metrics.SpeculativeDecoding.NumDraftTokens > 0 {
		out.DraftN = metrics.SpeculativeDecoding.NumDraftTokens
		out.DraftNAccepted = metrics.SpeculativeDecoding.NumAcceptedDraftTokens
	}
	out = out.withRates()
	encoded, err := json.Marshal(out)
	if err != nil {
		return nil, err
	}
	return encoded, nil
}

// withRates fills per-token and per-second fields from the counts and durations.
// A predicted_per_token_ms already set (vLLM mean inter-token latency) is kept.
func (t llamaTimings) withRates() llamaTimings {
	if t.PromptN > 0 && t.PromptMs > 0 {
		t.PromptPerTokenMs = t.PromptMs / float64(t.PromptN)
		t.PromptPerSecond = float64(t.PromptN) / t.PromptMs * 1000
	}
	if t.PredictedPerTokenMs == 0 && t.PredictedN > 0 && t.PredictedMs > 0 {
		t.PredictedPerTokenMs = t.PredictedMs / float64(t.PredictedN)
	}
	if t.PredictedN > 0 && t.PredictedMs > 0 {
		t.PredictedPerSecond = float64(t.PredictedN) / t.PredictedMs * 1000
	}
	return t
}

// timingsFromDurations builds a llama.cpp timings object from millisecond durations.
// Both durations at or below zero produce no object, so a client can measure time itself.
func timingsFromDurations(promptN, predictedN int, promptMs, predictedMs float64) (json.RawMessage, error) {
	if promptMs <= 0 && predictedMs <= 0 {
		return nil, nil
	}
	return json.Marshal(llamaTimings{
		PromptN:     promptN,
		PromptMs:    promptMs,
		PredictedN:  predictedN,
		PredictedMs: predictedMs,
	}.withRates())
}
