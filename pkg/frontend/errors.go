package frontend

import (
	"encoding/json"
	"net/http"
	"strings"
)

// apiError is the OpenAI error object. Code is the aiproxy reason, or what the backend sent.
type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Param   any    `json:"param"`
	Code    any    `json:"code"`
}

// errorType maps an HTTP status to an OpenAI error type.
func errorType(status int) string {
	switch {
	case status == http.StatusUnauthorized:
		return "authentication_error"
	case status == http.StatusForbidden:
		return "permission_error"
	case status == http.StatusNotFound:
		return "not_found_error"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status >= 500:
		return "server_error"
	default:
		return "invalid_request_error"
	}
}

func errorObject(status int, code, message string) json.RawMessage {
	b, _ := json.Marshal(apiError{Message: message, Type: errorType(status), Code: code})
	return b
}

func errorJSON(status int, code, message string) []byte {
	b, _ := json.Marshal(map[string]json.RawMessage{"error": errorObject(status, code, message)})
	return b
}

// writeError writes an OpenAI error body. code is a short machine-readable reason such as "model_not_found".
func writeError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(append(errorJSON(status, code, message), '\n'))
}

// proxyError writes a backend error with the backend status, rewritten into the OpenAI error shape.
func proxyError(w http.ResponseWriter, status int, body []byte) {
	b, _ := json.Marshal(map[string]json.RawMessage{"error": backendErrorObject(status, body)})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(append(b, '\n'))
}

// backendErrorObject returns the OpenAI error object for a backend error body. It reads the OpenAI and llama.cpp
// {"error":{...}} shape, the vLLM {"object":"error","message":...} shape, the FastAPI {"detail":...} shape and plain
// text. Extra keys in an error object, such as llama.cpp n_prompt_tokens and n_ctx, are kept.
func backendErrorObject(status int, body []byte) json.RawMessage {
	obj := map[string]json.RawMessage{}
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) == nil && top != nil {
		var s string
		switch {
		case isJSONObject(top["error"]):
			_ = json.Unmarshal(top["error"], &obj)
		case json.Unmarshal(top["error"], &s) == nil:
			obj["message"] = top["error"]
		case top["message"] != nil:
			for _, k := range []string{"message", "type", "param", "code"} {
				if v, ok := top[k]; ok {
					obj[k] = v
				}
			}
		case top["detail"] != nil:
			if json.Unmarshal(top["detail"], &s) != nil {
				s = string(top["detail"])
			}
			obj["message"], _ = json.Marshal(s)
		}
	}
	if _, ok := obj["message"]; !ok {
		obj["message"], _ = json.Marshal(strings.TrimSpace(string(body)))
	}
	if _, ok := obj["type"]; !ok {
		obj["type"], _ = json.Marshal(errorType(status))
	}
	for _, k := range []string{"param", "code"} {
		if _, ok := obj[k]; !ok {
			obj[k] = json.RawMessage("null")
		}
	}
	b, _ := json.Marshal(obj)
	return b
}

func isJSONObject(raw json.RawMessage) bool {
	s := strings.TrimSpace(string(raw))
	return strings.HasPrefix(s, "{")
}
