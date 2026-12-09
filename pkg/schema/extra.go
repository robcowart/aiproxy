package schema

import (
	"encoding/json"
	"reflect"
	"strings"
	"sync"
)

// Extra holds JSON object keys that a canonical type does not model. The OpenAI-compatible translators marshal the
// canonical types as-is, so these keys pass between client and backend unchanged. Other translators build native
// bodies field by field and ignore them.
type Extra map[string]json.RawMessage

var knownFields sync.Map

// jsonFields returns the JSON keys of the fields of struct type t.
func jsonFields(t reflect.Type) map[string]bool {
	if v, ok := knownFields.Load(t); ok {
		return v.(map[string]bool)
	}
	fields := make(map[string]bool, t.NumField())
	for i := range t.NumField() {
		f := t.Field(i)
		name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
		if name == "-" || !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}
		fields[name] = true
	}
	knownFields.Store(t, fields)
	return fields
}

// decodeExtra decodes data into v, which must point to a struct without a custom UnmarshalJSON, and returns the keys
// that v does not model.
func decodeExtra(data []byte, v any) (Extra, error) {
	if err := json.Unmarshal(data, v); err != nil {
		return nil, err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil, nil
	}
	known := jsonFields(reflect.TypeOf(v).Elem())
	var extra Extra
	for k, raw := range obj {
		if known[k] {
			continue
		}
		if extra == nil {
			extra = make(Extra)
		}
		extra[k] = raw
	}
	return extra, nil
}

// encodeExtra marshals v, which must not have a custom MarshalJSON, and adds the extra keys it does not already set.
func encodeExtra(v any, extra Extra) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil || len(extra) == 0 {
		return b, err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(b, &obj); err != nil {
		return nil, err
	}
	known := jsonFields(reflect.TypeOf(v))
	for k, raw := range extra {
		if _, set := obj[k]; set || known[k] {
			continue
		}
		obj[k] = raw
	}
	return json.Marshal(obj)
}

func (r *ChatRequest) UnmarshalJSON(data []byte) error {
	type plain ChatRequest
	extra, err := decodeExtra(data, (*plain)(r))
	r.Extra = extra
	return err
}

func (r ChatRequest) MarshalJSON() ([]byte, error) {
	type plain ChatRequest
	return encodeExtra(plain(r), r.Extra)
}

func (m *Message) UnmarshalJSON(data []byte) error {
	type plain Message
	extra, err := decodeExtra(data, (*plain)(m))
	m.Extra = extra
	return err
}

func (m Message) MarshalJSON() ([]byte, error) {
	type plain Message
	return encodeExtra(plain(m), m.Extra)
}

func (r *ChatResponse) UnmarshalJSON(data []byte) error {
	type plain ChatResponse
	extra, err := decodeExtra(data, (*plain)(r))
	r.Extra = extra
	return err
}

func (r ChatResponse) MarshalJSON() ([]byte, error) {
	type plain ChatResponse
	return encodeExtra(plain(r), r.Extra)
}

func (c *ChatChoice) UnmarshalJSON(data []byte) error {
	type plain ChatChoice
	extra, err := decodeExtra(data, (*plain)(c))
	c.Extra = extra
	return err
}

func (c ChatChoice) MarshalJSON() ([]byte, error) {
	type plain ChatChoice
	return encodeExtra(plain(c), c.Extra)
}

func (c *ChatStreamChunk) UnmarshalJSON(data []byte) error {
	type plain ChatStreamChunk
	extra, err := decodeExtra(data, (*plain)(c))
	c.Extra = extra
	return err
}

func (c ChatStreamChunk) MarshalJSON() ([]byte, error) {
	type plain ChatStreamChunk
	return encodeExtra(plain(c), c.Extra)
}

func (c *ChatStreamChoice) UnmarshalJSON(data []byte) error {
	type plain ChatStreamChoice
	extra, err := decodeExtra(data, (*plain)(c))
	c.Extra = extra
	return err
}

func (c ChatStreamChoice) MarshalJSON() ([]byte, error) {
	type plain ChatStreamChoice
	return encodeExtra(plain(c), c.Extra)
}

func (d *Delta) UnmarshalJSON(data []byte) error {
	type plain Delta
	extra, err := decodeExtra(data, (*plain)(d))
	d.Extra = extra
	return err
}

func (d Delta) MarshalJSON() ([]byte, error) {
	type plain Delta
	return encodeExtra(plain(d), d.Extra)
}

func (u *Usage) UnmarshalJSON(data []byte) error {
	type plain Usage
	extra, err := decodeExtra(data, (*plain)(u))
	u.Extra = extra
	return err
}

func (u Usage) MarshalJSON() ([]byte, error) {
	type plain Usage
	return encodeExtra(plain(u), u.Extra)
}

func (r *EmbeddingsRequest) UnmarshalJSON(data []byte) error {
	type plain EmbeddingsRequest
	extra, err := decodeExtra(data, (*plain)(r))
	r.Extra = extra
	return err
}

func (r EmbeddingsRequest) MarshalJSON() ([]byte, error) {
	type plain EmbeddingsRequest
	return encodeExtra(plain(r), r.Extra)
}

func (r *EmbeddingsResponse) UnmarshalJSON(data []byte) error {
	type plain EmbeddingsResponse
	extra, err := decodeExtra(data, (*plain)(r))
	r.Extra = extra
	return err
}

func (r EmbeddingsResponse) MarshalJSON() ([]byte, error) {
	type plain EmbeddingsResponse
	return encodeExtra(plain(r), r.Extra)
}

func (r *RerankRequest) UnmarshalJSON(data []byte) error {
	type plain RerankRequest
	extra, err := decodeExtra(data, (*plain)(r))
	r.Extra = extra
	return err
}

func (r RerankRequest) MarshalJSON() ([]byte, error) {
	type plain RerankRequest
	return encodeExtra(plain(r), r.Extra)
}
