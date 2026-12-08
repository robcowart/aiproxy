package schema

import (
	"encoding/json"
	"fmt"
	"strings"
)

// canonicalToolCall is one OpenAI function call, either a finished message call or one streamed fragment.
type canonicalToolCall struct {
	Index     int
	HasIndex  bool
	ID        string
	Name      string
	Arguments string
}

type openAIToolDef struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

// toolChoice is a parsed OpenAI tool_choice value.
type toolChoice struct {
	Kind string // auto, none, required, function
	Name string
}

func toolCallID(i int) string {
	return fmt.Sprintf("call_%d", i)
}

func parseOpenAITools(raw json.RawMessage) ([]openAIToolDef, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var tools []struct {
		Type     string `json:"type"`
		Function struct {
			Name        string          `json:"name"`
			Description string          `json:"description"`
			Parameters  json.RawMessage `json:"parameters"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &tools); err != nil {
		return nil, fmt.Errorf("decode tools: %w", err)
	}
	out := make([]openAIToolDef, 0, len(tools))
	for _, tool := range tools {
		if tool.Type != "" && tool.Type != "function" {
			continue
		}
		params := tool.Function.Parameters
		if len(params) == 0 || string(params) == "null" {
			params = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		out = append(out, openAIToolDef{
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			Parameters:  params,
		})
	}
	return out, nil
}

func parseToolChoice(raw json.RawMessage) (toolChoice, bool, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return toolChoice{}, false, nil
	}
	var kind string
	if err := json.Unmarshal(raw, &kind); err == nil {
		switch kind {
		case "auto", "none", "required":
			return toolChoice{Kind: kind}, true, nil
		default:
			return toolChoice{}, false, fmt.Errorf("tool_choice: unknown value %q", kind)
		}
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(raw, &obj); err != nil {
		return toolChoice{}, false, fmt.Errorf("tool_choice: %w", err)
	}
	name := obj.Function.Name
	if name == "" {
		name = obj.Name
	}
	if name == "" {
		return toolChoice{}, false, fmt.Errorf("tool_choice: function name is required")
	}
	return toolChoice{Kind: "function", Name: name}, true, nil
}

func parseOpenAIToolCalls(raw json.RawMessage) ([]canonicalToolCall, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var calls []struct {
		Index    *int   `json:"index"`
		ID       string `json:"id"`
		Function struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &calls); err != nil {
		return nil, fmt.Errorf("decode tool_calls: %w", err)
	}
	out := make([]canonicalToolCall, 0, len(calls))
	for i, call := range calls {
		tc := canonicalToolCall{
			Index:     i,
			ID:        call.ID,
			Name:      call.Function.Name,
			Arguments: argumentsAsString(call.Function.Arguments),
		}
		if call.Index != nil {
			tc.Index = *call.Index
			tc.HasIndex = true
		}
		out = append(out, tc)
	}
	return out, nil
}

func marshalToolCalls(calls []canonicalToolCall) (json.RawMessage, error) {
	if len(calls) == 0 {
		return nil, nil
	}
	type fn struct {
		Name      string `json:"name,omitempty"`
		Arguments string `json:"arguments"`
	}
	type call struct {
		Index    *int   `json:"index,omitempty"`
		ID       string `json:"id,omitempty"`
		Type     string `json:"type,omitempty"`
		Function fn     `json:"function"`
	}
	out := make([]call, len(calls))
	for i, c := range calls {
		out[i].ID = c.ID
		if c.ID != "" {
			out[i].Type = "function"
		}
		out[i].Function.Name = c.Name
		out[i].Function.Arguments = c.Arguments
		if c.HasIndex {
			idx := c.Index
			out[i].Index = &idx
		}
	}
	b, err := json.Marshal(out)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// rememberToolNames records assistant tool-call ids so a later tool result can be matched to a function name.
func rememberToolNames(m Message, names map[string]string) error {
	if m.Role != "assistant" || len(m.ToolCalls) == 0 {
		return nil
	}
	calls, err := parseOpenAIToolCalls(m.ToolCalls)
	if err != nil {
		return err
	}
	for _, call := range calls {
		if call.ID != "" && call.Name != "" {
			names[call.ID] = call.Name
		}
	}
	return nil
}

func argumentsAsString(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	return string(raw)
}

// argumentsAsObject parses a tool-call arguments string into a JSON object.
// An empty string becomes {}.
func argumentsAsObject(s string) (json.RawMessage, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return json.RawMessage(`{}`), nil
	}
	if !json.Valid([]byte(s)) || s[0] != '{' {
		return nil, fmt.Errorf("tool call arguments must be a JSON object")
	}
	return json.RawMessage(s), nil
}

// toolResultJSON turns tool-message content into a JSON object. A JSON object passes through.
// Any other content is wrapped as {"result":"..."}.
func toolResultJSON(raw json.RawMessage) (json.RawMessage, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return json.RawMessage(`{"result":""}`), nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		s = strings.TrimSpace(s)
		if s != "" && json.Valid([]byte(s)) && s[0] == '{' {
			return json.RawMessage(s), nil
		}
		b, err := json.Marshal(map[string]string{"result": s})
		if err != nil {
			return nil, err
		}
		return b, nil
	}
	if raw[0] == '{' {
		return raw, nil
	}
	text, err := messageContentToText(raw)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(map[string]string{"result": text})
	if err != nil {
		return nil, err
	}
	return b, nil
}

func toolResultText(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	text, err := messageContentToText(raw)
	if err == nil {
		return text, nil
	}
	return string(raw), nil
}
