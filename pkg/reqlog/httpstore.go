package reqlog

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
)

// Engine is the kind of cluster the request log writes to.
type Engine string

const (
	EngineElasticsearch Engine = "elasticsearch"
	EngineOpenSearch    Engine = "opensearch"
)

// httpStore implements store over the REST API, which is the same on both engines except for lifecycle policies.
// perform is the official client's transport, so it brings node selection, retries, compression and auth.
type httpStore struct {
	engine  Engine
	perform func(*http.Request) (*http.Response, error)
}

// maxErrorBody bounds how much of an error response is kept for messages.
const maxErrorBody = 4096

func (s *httpStore) do(ctx context.Context, method, path string, body []byte, contentType string) (int, []byte, error) {
	var r io.Reader
	if body != nil {
		r = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, path, r)
	if err != nil {
		return 0, nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", contentType)
	}
	req.Header.Set("Accept", "application/json")
	resp, err := s.perform(req)
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, b, nil
}

func statusError(op string, status int, body []byte) error {
	if len(body) > maxErrorBody {
		body = body[:maxErrorBody]
	}
	return fmt.Errorf("%s: HTTP %d: %s", op, status, strings.TrimSpace(string(body)))
}

func (s *httpStore) Ping(ctx context.Context) error {
	st, b, err := s.do(ctx, http.MethodGet, "/", nil, "")
	if err != nil {
		return err
	}
	if st != http.StatusOK {
		return statusError("ping", st, b)
	}
	return nil
}

func (s *httpStore) Bulk(ctx context.Context, ops []bulkOp) ([]bulkResult, error) {
	var buf bytes.Buffer
	for _, op := range ops {
		meta, err := marshal(map[string]any{"create": map[string]string{"_index": op.Index, "_id": op.ID}})
		if err != nil {
			return nil, err
		}
		buf.Write(meta)
		buf.WriteByte('\n')
		buf.Write(op.Body)
		buf.WriteByte('\n')
	}
	st, b, err := s.do(ctx, http.MethodPost, "/_bulk?filter_path=items.*.status,items.*.error.type,items.*.error.reason", buf.Bytes(), "application/x-ndjson")
	if err != nil {
		return nil, err
	}
	if st != http.StatusOK {
		return nil, statusError("bulk", st, b)
	}
	var resp struct {
		Items []map[string]struct {
			Status int `json:"status"`
			Error  struct {
				Type   string `json:"type"`
				Reason string `json:"reason"`
			} `json:"error"`
		} `json:"items"`
	}
	if err := json.Unmarshal(b, &resp); err != nil {
		return nil, fmt.Errorf("bulk: decode response: %w", err)
	}
	if len(resp.Items) != len(ops) {
		return nil, fmt.Errorf("bulk: %d results for %d documents", len(resp.Items), len(ops))
	}
	out := make([]bulkResult, len(ops))
	for i, item := range resp.Items {
		for _, r := range item {
			out[i] = bulkResult{Status: r.Status, Type: r.Error.Type, Reason: r.Error.Reason}
		}
	}
	return out, nil
}

func (s *httpStore) Search(ctx context.Context, q query) ([]hit, error) {
	body, err := q.body()
	if err != nil {
		return nil, err
	}
	st, b, err := s.do(ctx, http.MethodPost, "/"+url.PathEscape(q.Index)+"/_search?ignore_unavailable=true", body, "application/json")
	if err != nil {
		return nil, err
	}
	if st != http.StatusOK {
		return nil, statusError("search", st, b)
	}
	var resp struct {
		Hits struct {
			Hits []struct {
				ID     string          `json:"_id"`
				Source json.RawMessage `json:"_source"`
				Sort   []any           `json:"sort"`
			} `json:"hits"`
		} `json:"hits"`
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := dec.Decode(&resp); err != nil {
		return nil, fmt.Errorf("search: decode response: %w", err)
	}
	out := make([]hit, 0, len(resp.Hits.Hits))
	for _, h := range resp.Hits.Hits {
		out = append(out, hit{ID: h.ID, Source: h.Source, Sort: h.Sort})
	}
	return out, nil
}

func (s *httpStore) EnsureTemplate(ctx context.Context, name string, body []byte, mode Overwrite) error {
	path := "/_index_template/" + url.PathEscape(name)
	if mode == OverwriteIfNewer {
		st, b, err := s.do(ctx, http.MethodGet, path, nil, "")
		if err != nil {
			return err
		}
		switch st {
		case http.StatusNotFound:
		case http.StatusOK:
			var got struct {
				IndexTemplates []struct {
					IndexTemplate struct {
						Version int `json:"version"`
					} `json:"index_template"`
				} `json:"index_templates"`
			}
			if err := json.Unmarshal(b, &got); err != nil {
				return fmt.Errorf("get index template %s: %w", name, err)
			}
			var want struct {
				Version int `json:"version"`
			}
			_ = json.Unmarshal(body, &want)
			if len(got.IndexTemplates) > 0 && got.IndexTemplates[0].IndexTemplate.Version >= want.Version {
				return nil
			}
		default:
			return statusError("get index template "+name, st, b)
		}
	}
	if mode == OverwriteNever {
		path += "?create=true"
	}
	st, b, err := s.do(ctx, http.MethodPut, path, body, "application/json")
	if err != nil {
		return err
	}
	if mode == OverwriteNever && st == http.StatusBadRequest && bytes.Contains(b, []byte("already exists")) {
		return nil
	}
	if st != http.StatusOK {
		return statusError("put index template "+name, st, b)
	}
	return nil
}

func (s *httpStore) EnsurePolicy(ctx context.Context, name string, body []byte, mode Overwrite) error {
	if s.engine == EngineOpenSearch {
		return s.ensureISMPolicy(ctx, name, body, mode)
	}
	return s.ensureILMPolicy(ctx, name, body, mode)
}

func (s *httpStore) ensureILMPolicy(ctx context.Context, name string, body []byte, mode Overwrite) error {
	path := "/_ilm/policy/" + url.PathEscape(name)
	if mode != OverwriteAlways {
		st, b, err := s.do(ctx, http.MethodGet, path, nil, "")
		if err != nil {
			return err
		}
		switch st {
		case http.StatusNotFound:
		case http.StatusOK:
			if mode == OverwriteNever {
				return nil
			}
			var got map[string]struct {
				Policy json.RawMessage `json:"policy"`
			}
			if err := json.Unmarshal(b, &got); err != nil {
				return fmt.Errorf("get ILM policy %s: %w", name, err)
			}
			var want struct {
				Policy json.RawMessage `json:"policy"`
			}
			_ = json.Unmarshal(body, &want)
			if ilmVersion(got[name].Policy) >= ilmVersion(want.Policy) {
				return nil
			}
		default:
			return statusError("get ILM policy "+name, st, b)
		}
	}
	st, b, err := s.do(ctx, http.MethodPut, path, body, "application/json")
	if err != nil {
		return err
	}
	if st != http.StatusOK {
		return statusError("put ILM policy "+name, st, b)
	}
	return nil
}

func ilmVersion(policy json.RawMessage) int {
	var p struct {
		Meta struct {
			Version int `json:"aiproxy_version"`
		} `json:"_meta"`
	}
	_ = json.Unmarshal(policy, &p)
	return p.Meta.Version
}

var ismVersionRE = regexp.MustCompile(`aiproxy_version (\d+)`)

// ismVersion reads the version from the policy description, because ISM policies have no _meta.
func ismVersion(policy json.RawMessage) int {
	var p struct {
		Description string `json:"description"`
	}
	_ = json.Unmarshal(policy, &p)
	m := ismVersionRE.FindStringSubmatch(p.Description)
	if m == nil {
		return 0
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

func (s *httpStore) ensureISMPolicy(ctx context.Context, name string, body []byte, mode Overwrite) error {
	path := "/_plugins/_ism/policies/" + url.PathEscape(name)
	st, b, err := s.do(ctx, http.MethodGet, path, nil, "")
	if err != nil {
		return err
	}
	switch st {
	case http.StatusNotFound:
	case http.StatusOK:
		if mode == OverwriteNever {
			return nil
		}
		var got struct {
			SeqNo       int64           `json:"_seq_no"`
			PrimaryTerm int64           `json:"_primary_term"`
			Policy      json.RawMessage `json:"policy"`
		}
		if err := json.Unmarshal(b, &got); err != nil {
			return fmt.Errorf("get ISM policy %s: %w", name, err)
		}
		if mode == OverwriteIfNewer {
			var want struct {
				Policy json.RawMessage `json:"policy"`
			}
			_ = json.Unmarshal(body, &want)
			if ismVersion(got.Policy) >= ismVersion(want.Policy) {
				return nil
			}
		}
		path += fmt.Sprintf("?if_seq_no=%d&if_primary_term=%d", got.SeqNo, got.PrimaryTerm)
	default:
		return statusError("get ISM policy "+name, st, b)
	}
	st, b, err = s.do(ctx, http.MethodPut, path, body, "application/json")
	if err != nil {
		return err
	}
	if st != http.StatusOK && st != http.StatusCreated {
		return statusError("put ISM policy "+name, st, b)
	}
	return nil
}
