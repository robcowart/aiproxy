package reqlog

import (
	"context"
	"encoding/json"
	"time"
)

// Overwrite selects when an existing index template or lifecycle policy is replaced.
type Overwrite string

const (
	OverwriteNever   Overwrite = "never"
	OverwriteAlways  Overwrite = "always"
	OverwriteIfNewer Overwrite = "if_newer"
)

// store is the part of Elasticsearch or OpenSearch that the request log uses.
type store interface {
	Ping(ctx context.Context) error
	// Bulk creates the documents and returns one result per op, in order. An error means no result is known.
	Bulk(ctx context.Context, ops []bulkOp) ([]bulkResult, error)
	Search(ctx context.Context, q query) ([]hit, error)
	EnsureTemplate(ctx context.Context, name string, body []byte, mode Overwrite) error
	EnsurePolicy(ctx context.Context, name string, body []byte, mode Overwrite) error
}

type bulkOp struct {
	Index string
	ID    string
	Body  []byte
}

type bulkResult struct {
	Status int
	Type   string
	Reason string
}

// query is the subset of the search DSL the reader needs: exact matches on keyword fields, an @timestamp range,
// ascending sorts and search_after paging.
type query struct {
	Index          string
	Terms          map[string]string
	NotTerms       map[string]string
	From, To       time.Time
	Sort           []string
	SearchAfter    []any
	Size           int
	SourceExcludes []string
}

type hit struct {
	ID     string
	Source json.RawMessage
	Sort   []any
}

func (q query) body() ([]byte, error) {
	var filter, mustNot []any
	for f, v := range q.Terms {
		filter = append(filter, map[string]any{"term": map[string]any{f: v}})
	}
	for f, v := range q.NotTerms {
		mustNot = append(mustNot, map[string]any{"term": map[string]any{f: v}})
	}
	if !q.From.IsZero() || !q.To.IsZero() {
		r := map[string]any{"format": "strict_date_optional_time_nanos"}
		if !q.From.IsZero() {
			r["gte"] = q.From.UTC().Format(time.RFC3339Nano)
		}
		if !q.To.IsZero() {
			r["lte"] = q.To.UTC().Format(time.RFC3339Nano)
		}
		filter = append(filter, map[string]any{"range": map[string]any{"@timestamp": r}})
	}
	b := map[string]any{
		"size":             q.Size,
		"track_total_hits": false,
		"query":            map[string]any{"bool": map[string]any{"filter": filter, "must_not": mustNot}},
	}
	if len(q.Sort) > 0 {
		var sort []any
		for _, f := range q.Sort {
			sort = append(sort, map[string]any{f: "asc"})
		}
		b["sort"] = sort
	}
	if len(q.SearchAfter) > 0 {
		b["search_after"] = q.SearchAfter
	}
	if len(q.SourceExcludes) > 0 {
		b["_source"] = map[string]any{"excludes": q.SourceExcludes}
	}
	return marshal(b)
}
