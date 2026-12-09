package schema

import (
	"encoding/json"
	"maps"
)

// Reasoning is the OpenRouter reasoning request object. Effort is one of xhigh, high, medium, low, minimal or none.
// MaxTokens is a thinking budget. Exclude keeps reasoning out of the response.
type Reasoning struct {
	Effort    string `json:"effort,omitempty"`
	MaxTokens *int   `json:"max_tokens,omitempty"`
	Exclude   bool   `json:"exclude,omitempty"`
	Enabled   *bool  `json:"enabled,omitempty"`
}

// reasoningPlan is the reasoning a request asks for, from reasoning and reasoning_effort together.
type reasoningPlan struct {
	set     bool
	off     bool
	effort  string
	budget  int
	exclude bool
}

func (p reasoningPlan) on() bool { return p.set && !p.off }

// reasoningPlan reads reasoning_effort first, as the native field, then the reasoning object.
func (r *ChatRequest) reasoningPlan() reasoningPlan {
	p := reasoningPlan{effort: r.ReasoningEffort}
	if rs := r.Reasoning; rs != nil {
		p.set = true
		if p.effort == "" {
			p.effort = rs.Effort
		}
		if rs.MaxTokens != nil && *rs.MaxTokens > 0 {
			p.budget = *rs.MaxTokens
		}
		p.exclude = rs.Exclude
		if rs.Enabled != nil && !*rs.Enabled {
			p.off = true
		}
	}
	if p.effort != "" {
		p.set = true
	}
	if p.effort == "none" {
		p.off = true
		p.effort = ""
	}
	return p
}

// ExcludeReasoning reports whether the client asked for reasoning to be left out of the response.
func (r *ChatRequest) ExcludeReasoning() bool {
	return r.Reasoning != nil && r.Reasoning.Exclude
}

// effortRatios are the shares of max_tokens used as a thinking budget, as OpenRouter maps them.
var effortRatios = map[string]float64{"xhigh": 0.95, "high": 0.8, "medium": 0.5, "low": 0.2, "minimal": 0.1}

func effortBudget(effort string, maxTokens int) int {
	ratio, ok := effortRatios[effort]
	if !ok {
		ratio = effortRatios["medium"]
	}
	return int(ratio * float64(maxTokens))
}

// With returns a copy of e with key set, unless e already has key.
func (e Extra) With(key string, v any) Extra {
	if _, ok := e[key]; ok {
		return e
	}
	out := maps.Clone(e)
	if out == nil {
		out = Extra{}
	}
	out[key], _ = json.Marshal(v)
	return out
}

// mergeObject adds the keys of add that raw does not set. raw must be empty or a JSON object.
func mergeObject(raw json.RawMessage, add map[string]any) json.RawMessage {
	obj := map[string]json.RawMessage{}
	if len(raw) > 0 && json.Unmarshal(raw, &obj) != nil {
		return raw
	}
	if obj == nil {
		obj = map[string]json.RawMessage{}
	}
	for k, v := range add {
		if _, ok := obj[k]; !ok {
			obj[k], _ = json.Marshal(v)
		}
	}
	b, err := json.Marshal(obj)
	if err != nil {
		return raw
	}
	return b
}
