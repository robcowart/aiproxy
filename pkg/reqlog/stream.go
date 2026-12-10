package reqlog

import (
	"bytes"
	"encoding/json"
	"io"
	"sort"

	"github.com/robcowart/aiproxy/pkg/schema"
)

// assembleStream turns a captured SSE response into the single response object a non-streaming request would have
// returned. OpenAI chat and text completion chunks and llama.cpp /infill frames are merged. Any other stream is kept
// as {"object":"aiproxy.stream","frames":[...]}, with each frame's data as sent.
func assembleStream(body []byte) map[string]any {
	sc := schema.NewSSEScanner(bytes.NewReader(body))
	var frames []map[string]any
	var raw []string
	decodable := true
	for {
		ev, err := sc.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			decodable = false
			break
		}
		if ev == nil || len(ev.Data) == 0 {
			continue
		}
		data := bytes.TrimSpace(ev.Data)
		if string(data) == "[DONE]" {
			continue
		}
		raw = append(raw, string(data))
		v, err := decodeValue(data)
		obj, ok := v.(map[string]any)
		if err != nil || !ok {
			decodable = false
			continue
		}
		frames = append(frames, obj)
	}
	if !decodable || len(frames) == 0 {
		return map[string]any{"object": "aiproxy.stream", "frames": raw}
	}
	switch frames[0]["object"] {
	case "chat.completion.chunk", "text_completion":
		return mergeChoiceFrames(frames)
	}
	if _, ok := frames[0]["content"]; ok {
		return mergeInfillFrames(frames)
	}
	return map[string]any{"object": "aiproxy.stream", "frames": raw}
}

// mergeChoiceFrames merges OpenAI chat.completion.chunk or text_completion frames. Top-level fields keep the last
// value seen, choices are merged by index.
func mergeChoiceFrames(frames []map[string]any) map[string]any {
	out := map[string]any{}
	choices := map[int64]map[string]any{}
	for _, f := range frames {
		for k, v := range f {
			if k != "choices" {
				out[k] = v
			}
		}
		list, _ := f["choices"].([]any)
		for _, c := range list {
			ch, ok := c.(map[string]any)
			if !ok {
				continue
			}
			idx := jsonInt(ch["index"])
			acc, ok := choices[idx]
			if !ok {
				acc = map[string]any{"index": ch["index"], "finish_reason": nil}
				choices[idx] = acc
			}
			mergeChoice(acc, ch)
		}
	}
	if out["object"] == "chat.completion.chunk" {
		out["object"] = "chat.completion"
	}
	idxs := make([]int64, 0, len(choices))
	for i := range choices {
		idxs = append(idxs, i)
	}
	sort.Slice(idxs, func(i, j int) bool { return idxs[i] < idxs[j] })
	list := make([]any, 0, len(idxs))
	for _, i := range idxs {
		ch := choices[i]
		if msg, ok := ch["message"].(map[string]any); ok {
			if calls, ok := msg["tool_calls"].([]any); ok {
				for _, tc := range calls {
					delete(objOf(tc), "index")
				}
			}
		}
		list = append(list, ch)
	}
	out["choices"] = list
	return out
}

func mergeChoice(acc, ch map[string]any) {
	for k, v := range ch {
		switch k {
		case "index":
		case "delta":
			d, ok := v.(map[string]any)
			if !ok {
				continue
			}
			msg, ok := acc["message"].(map[string]any)
			if !ok {
				msg = map[string]any{}
				acc["message"] = msg
			}
			mergeDelta(msg, d)
		case "text":
			concatString(acc, k, v)
		case "logprobs":
			acc[k] = mergeArrays(acc[k], v)
		default:
			if v != nil {
				acc[k] = v
			}
		}
	}
}

func mergeDelta(msg, d map[string]any) {
	for k, v := range d {
		switch k {
		case "content", "reasoning_content", "reasoning", "refusal":
			concatString(msg, k, v)
		case "tool_calls":
			in, _ := v.([]any)
			cur, _ := msg[k].([]any)
			msg[k] = mergeToolCalls(cur, in)
		default:
			if v != nil {
				msg[k] = v
			}
		}
	}
}

// mergeToolCalls merges streamed tool call pieces by their index field. Strings in function are joined.
func mergeToolCalls(cur, in []any) []any {
	for _, t := range in {
		tc, ok := t.(map[string]any)
		if !ok {
			continue
		}
		var acc map[string]any
		if idx, ok := tc["index"]; ok {
			for _, c := range cur {
				if co := objOf(c); co != nil && jsonInt(co["index"]) == jsonInt(idx) {
					acc = co
				}
			}
		}
		if acc == nil {
			acc = map[string]any{}
			cur = append(cur, acc)
		}
		for k, v := range tc {
			if k != "function" {
				if s, ok := v.(string); !ok || s != "" {
					acc[k] = v
				}
				continue
			}
			fn, ok := v.(map[string]any)
			if !ok {
				continue
			}
			accFn, ok := acc["function"].(map[string]any)
			if !ok {
				accFn = map[string]any{}
				acc["function"] = accFn
			}
			for fk, fv := range fn {
				if _, isStr := fv.(string); isStr {
					concatString(accFn, fk, fv)
				} else if fv != nil {
					accFn[fk] = fv
				}
			}
		}
	}
	return cur
}

// mergeInfillFrames merges llama.cpp /infill frames: content is joined, tokens and probabilities are appended, and
// every other field keeps the last value.
func mergeInfillFrames(frames []map[string]any) map[string]any {
	out := map[string]any{}
	for _, f := range frames {
		for k, v := range f {
			switch k {
			case "content":
				concatString(out, k, v)
			case "tokens", "completion_probabilities":
				out[k] = mergeArrays(out[k], v)
			default:
				out[k] = v
			}
		}
	}
	return out
}

func concatString(m map[string]any, k string, v any) {
	s, ok := v.(string)
	if !ok {
		if _, exists := m[k]; !exists || v != nil {
			m[k] = v
		}
		return
	}
	prev, _ := m[k].(string)
	m[k] = prev + s
}

// mergeArrays appends arrays, and the arrays inside objects such as logprobs. Other values replace cur.
func mergeArrays(cur, in any) any {
	switch t := in.(type) {
	case nil:
		return cur
	case []any:
		if c, ok := cur.([]any); ok {
			return append(c, t...)
		}
		return t
	case map[string]any:
		c, ok := cur.(map[string]any)
		if !ok {
			return t
		}
		for k, v := range t {
			c[k] = mergeArrays(c[k], v)
		}
		return c
	}
	return in
}

func jsonInt(v any) int64 {
	switch t := v.(type) {
	case json.Number:
		n, _ := t.Int64()
		return n
	case float64:
		return int64(t)
	case int:
		return int64(t)
	}
	return 0
}
