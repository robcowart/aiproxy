package reqlog

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"sync"
	"time"
)

// memStore is an in-memory store with create-only bulk semantics and the query subset the reader uses.
type memStore struct {
	mu        sync.Mutex
	docs      map[string][]memDoc
	templates map[string][]byte
	policies  map[string][]byte
	// reject, when set, can fail one op with the returned status and error type.
	reject  func(op bulkOp) (int, string)
	bulkErr error
	pingErr error
	calls   int
}

type memDoc struct {
	id  string
	src map[string]any
	raw []byte
}

func newMemStore() *memStore {
	return &memStore{docs: map[string][]memDoc{}, templates: map[string][]byte{}, policies: map[string][]byte{}}
}

func (m *memStore) Ping(context.Context) error { return m.pingErr }

func (m *memStore) Bulk(_ context.Context, ops []bulkOp) ([]bulkResult, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls++
	if m.bulkErr != nil {
		return nil, m.bulkErr
	}
	res := make([]bulkResult, len(ops))
	for i, op := range ops {
		if m.reject != nil {
			if st, typ := m.reject(op); st != 0 {
				res[i] = bulkResult{Status: st, Type: typ}
				continue
			}
		}
		exists := false
		for _, d := range m.docs[op.Index] {
			if d.id == op.ID {
				exists = true
			}
		}
		if exists {
			res[i] = bulkResult{Status: http.StatusConflict, Type: "version_conflict_engine_exception"}
			continue
		}
		src, err := decodeObject(op.Body)
		if err != nil {
			res[i] = bulkResult{Status: http.StatusBadRequest, Type: "document_parsing_exception"}
			continue
		}
		m.docs[op.Index] = append(m.docs[op.Index], memDoc{id: op.ID, src: src, raw: op.Body})
		res[i] = bulkResult{Status: http.StatusCreated}
	}
	return res, nil
}

func (m *memStore) Search(_ context.Context, q query) ([]hit, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []hit
	for _, d := range m.docs[q.Index] {
		if !m.match(d, q) {
			continue
		}
		h := hit{ID: d.id}
		for _, f := range q.Sort {
			h.Sort = append(h.Sort, fieldValue(d.src, f))
		}
		src := map[string]any{}
		for k, v := range d.src {
			src[k] = v
		}
		for _, f := range q.SourceExcludes {
			delete(src, f)
		}
		h.Source, _ = marshal(src)
		out = append(out, h)
	}
	sort.SliceStable(out, func(i, j int) bool { return compareSort(out[i].Sort, out[j].Sort) < 0 })
	if len(q.SearchAfter) > 0 {
		after := make([]any, len(q.SearchAfter))
		for i, v := range q.SearchAfter {
			after[i] = fmt.Sprint(v)
		}
		i := sort.Search(len(out), func(i int) bool { return compareSort(out[i].Sort, after) > 0 })
		out = out[i:]
	}
	if q.Size > 0 && len(out) > q.Size {
		out = out[:q.Size]
	}
	return out, nil
}

func (m *memStore) match(d memDoc, q query) bool {
	for f, v := range q.Terms {
		if fieldValue(d.src, f) != v {
			return false
		}
	}
	for f, v := range q.NotTerms {
		if fieldValue(d.src, f) == v {
			return false
		}
	}
	if !q.From.IsZero() || !q.To.IsZero() {
		ts, err := time.Parse(time.RFC3339Nano, fieldValue(d.src, "@timestamp"))
		if err != nil || (!q.From.IsZero() && ts.Before(q.From)) || (!q.To.IsZero() && ts.After(q.To)) {
			return false
		}
	}
	return true
}

func (m *memStore) EnsureTemplate(_ context.Context, name string, body []byte, mode Overwrite) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.templates[name]; !ok || mode != OverwriteNever {
		m.templates[name] = body
	}
	return nil
}

func (m *memStore) EnsurePolicy(_ context.Context, name string, body []byte, mode Overwrite) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.policies[name]; !ok || mode != OverwriteNever {
		m.policies[name] = body
	}
	return nil
}

func (m *memStore) count(index string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.docs[index])
}

func (m *memStore) remove(index string, keep func(src map[string]any) bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []memDoc
	for _, d := range m.docs[index] {
		if keep(d.src) {
			out = append(out, d)
		}
	}
	m.docs[index] = out
}

// fieldValue returns a dotted field of src as a string, for term matching and sorting.
func fieldValue(src map[string]any, field string) string {
	var cur any = src
	for _, k := range splitDots(field) {
		m, ok := cur.(map[string]any)
		if !ok {
			return ""
		}
		cur = m[k]
	}
	if cur == nil {
		return ""
	}
	return fmt.Sprint(cur)
}

func splitDots(f string) []string {
	if f == "@timestamp" {
		return []string{f}
	}
	var out []string
	start := 0
	for i := 0; i < len(f); i++ {
		if f[i] == '.' {
			out = append(out, f[start:i])
			start = i + 1
		}
	}
	return append(out, f[start:])
}

// compareSort compares sort keys: numbers numerically, everything else as strings.
func compareSort(a, b []any) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		as, bs := fmt.Sprint(a[i]), fmt.Sprint(b[i])
		var an, bn json.Number = json.Number(as), json.Number(bs)
		if af, err := an.Int64(); err == nil {
			if bf, err := bn.Int64(); err == nil {
				if af != bf {
					if af < bf {
						return -1
					}
					return 1
				}
				continue
			}
		}
		if as != bs {
			if as < bs {
				return -1
			}
			return 1
		}
	}
	return 0
}
