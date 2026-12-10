package reqlog

import (
	"encoding/base64"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/robcowart/aiproxy/pkg/schema"
)

// formatVersion is the version of the document layout, stored in aiproxy.format_version.
const formatVersion = 1

const ecsVersion = "8.17.0"

// Entry is one client request and its response, as captured by the frontend.
type Entry struct {
	EventID   string
	Start     time.Time
	End       time.Time
	FirstByte time.Time

	RequestID string
	SessionID string
	Method    string
	Path      string
	Query     string
	UserAgent string

	// ClientIP is the original client, from X-Forwarded-For when the peer is a trusted proxy. ClientPort is only set
	// when the client connected directly. SourceIP and SourcePort are the TCP peer.
	ClientIP   string
	ClientPort int
	SourceIP   string
	SourcePort int

	Route    string
	Model    string
	Pool     string
	Schema   string
	Instance string
	Stream   bool

	Status        int
	RequestBytes  int64
	ResponseBytes int64
	ResponseType  string

	Usage     *schema.Usage
	Attempts  []Attempt
	Overrides map[string]any
	// ExcludedReasoning is the reasoning removed from the response because the client excluded it, by choice index.
	ExcludedReasoning map[int]string

	// Bodies is set when RequestBody and ResponseBody were captured.
	Bodies       bool
	RequestBody  []byte
	ResponseBody []byte
}

// Attempt is one model tried for a request, in order.
type Attempt struct {
	Model    string `json:"model,omitempty"`
	Pool     string `json:"pool,omitempty"`
	Instance string `json:"instance,omitempty"`
	Status   int    `json:"status,omitempty"`
	Error    string `json:"error,omitempty"`
}

// size estimates the memory an entry holds while queued.
func (e *Entry) size() int64 {
	return int64(len(e.RequestBody) + len(e.ResponseBody) + 2048)
}

// buildDocument returns the main document for e, before it is split.
func buildDocument(e *Entry) map[string]any {
	event := map[string]any{
		"id":       e.EventID,
		"dataset":  "aiproxy.requests",
		"start":    formatTime(e.Start),
		"end":      formatTime(e.End),
		"duration": e.End.Sub(e.Start).Nanoseconds(),
	}
	doc := map[string]any{
		"@timestamp": formatTime(e.Start),
		"ecs":        map[string]any{"version": ecsVersion},
		"event":      event,
		"url":        compact(map[string]any{"path": e.Path, "query": e.Query}),
		"http": map[string]any{
			"request": compact(map[string]any{"id": e.RequestID, "method": e.Method, "bytes": e.RequestBytes}),
			"response": compact(map[string]any{
				"status_code": e.Status,
				"bytes":       e.ResponseBytes,
				"mime_type":   mimeType(e.ResponseType),
			}),
		},
	}
	if c := endpoint(e.ClientIP, e.ClientPort); c != nil {
		doc["client"] = c
	}
	if s := endpoint(e.SourceIP, e.SourcePort); s != nil {
		doc["source"] = s
	}
	if e.UserAgent != "" {
		doc["user_agent"] = map[string]any{"original": e.UserAgent}
	}

	ap := compact(map[string]any{
		"format_version": formatVersion,
		"request_id":     e.RequestID,
		"session_id":     e.SessionID,
		"route":          e.Route,
		"model":          e.Model,
		"pool":           e.Pool,
		"schema":         e.Schema,
		"instance":       e.Instance,
	})
	ap["stream"] = e.Stream
	if !e.FirstByte.IsZero() {
		ap["time_to_first_token"] = e.FirstByte.Sub(e.Start).Nanoseconds()
	}
	if e.Usage != nil {
		ap["usage"] = map[string]any{
			"prompt_tokens":     e.Usage.PromptTokens,
			"completion_tokens": e.Usage.CompletionTokens,
			"total_tokens":      e.Usage.TotalTokens,
		}
	}
	if len(e.Attempts) > 0 {
		list := make([]any, 0, len(e.Attempts))
		for _, a := range e.Attempts {
			list = append(list, compact(map[string]any{
				"model": a.Model, "pool": a.Pool, "instance": a.Instance, "status": a.Status, "error": a.Error,
			}))
		}
		ap["attempts"] = list
	}
	if len(e.Overrides) > 0 {
		ap["overrides"] = e.Overrides
	}
	doc["aiproxy"] = ap

	failed := e.Status >= 400
	if e.Bodies {
		ap["bodies"] = "full"
		setBody(doc, ap, "request", e.RequestBody, false)
		resp := setBody(doc, ap, "response", e.ResponseBody, strings.HasPrefix(mimeType(e.ResponseType), "text/event-stream"))
		if resp != nil {
			if _, ok := resp["error"]; ok {
				failed = true
			}
			if len(e.ExcludedReasoning) > 0 {
				addReasoning(resp, e.ExcludedReasoning)
				ap["reasoning_excluded"] = true
			}
		}
	} else {
		ap["bodies"] = "metadata"
	}
	if failed {
		event["outcome"] = "failure"
	} else {
		event["outcome"] = "success"
	}
	return doc
}

// setBody stores a body under key when it is a JSON object, else as a string in aiproxy.<key>_body (base64 in
// <key>_body_base64 when it is not UTF-8). A stream body is first merged into one object.
func setBody(doc, ap map[string]any, key string, body []byte, stream bool) map[string]any {
	if len(body) == 0 {
		return nil
	}
	if stream {
		obj := assembleStream(body)
		doc[key] = obj
		return obj
	}
	if v, err := decodeValue(body); err == nil {
		if obj, ok := v.(map[string]any); ok {
			doc[key] = obj
			return obj
		}
	}
	if utf8.Valid(body) {
		ap[key+"_body"] = string(body)
	} else {
		ap[key+"_body_base64"] = base64.StdEncoding.EncodeToString(body)
	}
	return nil
}

// addReasoning puts reasoning the client excluded back into the logged chat response.
func addReasoning(resp map[string]any, byChoice map[int]string) {
	choices, _ := resp["choices"].([]any)
	for _, c := range choices {
		ch := objOf(c)
		if ch == nil {
			continue
		}
		text, ok := byChoice[int(jsonInt(ch["index"]))]
		if !ok || text == "" {
			continue
		}
		msg, ok := ch["message"].(map[string]any)
		if !ok {
			msg = map[string]any{}
			ch["message"] = msg
		}
		if cur, _ := msg["reasoning_content"].(string); cur == "" {
			msg["reasoning_content"] = text
		}
	}
}

func endpoint(ip string, port int) map[string]any {
	if ip == "" {
		return nil
	}
	m := map[string]any{"ip": ip, "address": ip}
	if port > 0 {
		m["port"] = port
	}
	return m
}

func mimeType(ct string) string {
	mt, _, _ := strings.Cut(ct, ";")
	return strings.TrimSpace(strings.ToLower(mt))
}

func formatTime(t time.Time) string {
	return t.UTC().Format(time.RFC3339Nano)
}

// compact drops empty strings and zero numbers.
func compact(m map[string]any) map[string]any {
	for k, v := range m {
		switch t := v.(type) {
		case string:
			if t == "" {
				delete(m, k)
			}
		case int:
			if t == 0 {
				delete(m, k)
			}
		case int64:
			if t == 0 {
				delete(m, k)
			}
		}
	}
	return m
}
