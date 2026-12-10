package reqlog

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"
)

// ErrNotFound is returned when no main document has the event id.
var ErrNotFound = errors.New("request log entry not found")

// ErrOmitted is returned by OpenValue for media stored as a digest only.
var ErrOmitted = errors.New("value was not stored (media: digest)")

const (
	// lookupWindow limits the @timestamp range searched around the time in a UUIDv7 event id, so only the backing
	// indices of that time are read.
	lookupWindow = 10 * time.Minute
	// chunkPageSize bounds the chunks fetched per search. Raw chunks can be 4 MiB each.
	chunkPageSize = 16
)

// Reader reads logged exchanges back.
type Reader struct {
	st          store
	index       string
	chunksIndex string
}

// GetOptions controls Reader.Get.
type GetOptions struct {
	// InlineMedia puts base64 media back in place. Without it, media stays an aiproxy-chunk://<event.id>/<path>
	// reference that OpenValue can stream, and media chunks are not fetched.
	InlineMedia bool
}

// ValueInfo describes a value returned by OpenValue.
type ValueInfo struct {
	// Op is how the value was stored: text, base64 (media), json, or "" when it is in the main document.
	Op     string
	Mime   string
	Bytes  int
	SHA256 string
}

// Get rebuilds the request and response of the exchange with eventID. Missing or damaged chunks do not fail it: the
// record is returned with Complete unset and the affected paths in Missing.
func (r *Reader) Get(ctx context.Context, eventID string, opt GetOptions) (*Record, error) {
	main, err := r.main(ctx, eventID)
	if err != nil {
		return nil, err
	}
	q := r.chunkQuery(eventID)
	if !opt.InlineMedia {
		q.NotTerms = map[string]string{"chunk.encoding": opMedia}
	}
	var chunks []chunkDoc
	if err := r.eachChunk(ctx, q, func(c chunkDoc) error {
		chunks = append(chunks, c)
		return nil
	}); err != nil {
		return nil, err
	}
	return rebuild(main, chunks, opt.InlineMedia)
}

// OpenValue streams one value of an exchange, such as request.messages[0].content_parts[1].image_url.url, without
// holding all of it in memory. Strings are returned as their text; other values as JSON. Media is returned as
// stored: a data URL, or plain base64 for input_audio and input_video. The reader fails with an error at the end
// when the value does not match its sha256.
func (r *Reader) OpenValue(ctx context.Context, eventID, path string) (io.ReadCloser, ValueInfo, error) {
	p, err := ParsePath(path)
	if err != nil {
		return nil, ValueInfo{}, err
	}
	main, err := r.main(ctx, eventID)
	if err != nil {
		return nil, ValueInfo{}, err
	}
	doc, err := decodeObject(main)
	if err != nil {
		return nil, ValueInfo{}, err
	}
	var entry *manifestEntry
	if raw, ok := objAt(doc, "aiproxy")["manifest"]; ok {
		var manifest []manifestEntry
		b, _ := marshal(raw)
		if err := json.Unmarshal(b, &manifest); err != nil {
			return nil, ValueInfo{}, fmt.Errorf("decode manifest: %w", err)
		}
		for i := range manifest {
			e := manifest[i]
			if e.Path != path {
				continue
			}
			switch e.Op {
			case opOmitted:
				return nil, ValueInfo{Op: e.Op, Mime: e.Mime, Bytes: e.Bytes, SHA256: e.SHA256}, ErrOmitted
			case opText, opMedia, opJSON:
				entry = &e
			}
		}
	}

	current, found := p.lookup(doc)
	if entry == nil || !found {
		// The value is in the main document, or inside a container that was itself moved; rebuild it whole.
		rec, err := r.Get(ctx, eventID, GetOptions{InlineMedia: true})
		if err != nil {
			return nil, ValueInfo{}, err
		}
		v, ok := recordValue(rec, p)
		if !ok {
			return nil, ValueInfo{}, fmt.Errorf("%s: %w", path, ErrNotFound)
		}
		b := valueBytes(v)
		info := ValueInfo{Bytes: len(b), SHA256: hex.EncodeToString(sha256Sum(b))}
		if entry != nil {
			info.Op, info.Mime = entry.Op, entry.Mime
		}
		return io.NopCloser(bytes.NewReader(b)), info, nil
	}

	info := ValueInfo{Op: entry.Op, Mime: entry.Mime, Bytes: entry.Bytes, SHA256: entry.SHA256}
	pr, pw := io.Pipe()
	go func() {
		h := sha256.New()
		n := 0
		w := io.MultiWriter(pw, h)
		write := func(s string) error {
			n += len(s)
			_, err := io.WriteString(w, s)
			return err
		}
		if entry.Op == opText {
			preview, _ := current.(string)
			if err := write(preview); err != nil {
				pw.CloseWithError(err)
				return
			}
		}
		q := r.chunkQuery(eventID)
		q.Terms["chunk.path"] = path
		want := 1
		err := r.eachChunk(ctx, q, func(c chunkDoc) error {
			if c.Chunk.Seq != want {
				return fmt.Errorf("%s: chunk %d missing", path, want)
			}
			want++
			if c.Chunk.Encoding == opText {
				return write(c.Text)
			}
			return write(c.Raw)
		})
		if err == nil && (want != entry.Chunks+1 || n != entry.Bytes || hex.EncodeToString(h.Sum(nil)) != entry.SHA256) {
			err = fmt.Errorf("%s: value is incomplete or does not match its sha256", path)
		}
		pw.CloseWithError(err)
	}()
	return pr, info, nil
}

func (r *Reader) main(ctx context.Context, eventID string) ([]byte, error) {
	q := query{Index: r.index, Terms: map[string]string{"event.id": eventID}, Size: 1}
	if t, ok := eventTime(eventID); ok {
		q.From, q.To = t.Add(-lookupWindow), t.Add(lookupWindow)
	}
	hits, err := r.st.Search(ctx, q)
	if err != nil {
		return nil, err
	}
	if len(hits) == 0 {
		return nil, ErrNotFound
	}
	return hits[0].Source, nil
}

func (r *Reader) chunkQuery(eventID string) query {
	q := query{
		Index: r.chunksIndex,
		Terms: map[string]string{"event.id": eventID},
		Sort:  []string{"chunk.path", "chunk.seq"},
		Size:  chunkPageSize,
	}
	if t, ok := eventTime(eventID); ok {
		q.From, q.To = t.Add(-lookupWindow), t.Add(lookupWindow)
	}
	return q
}

// eachChunk calls fn for every chunk that matches q, in sort order, one page at a time.
func (r *Reader) eachChunk(ctx context.Context, q query, fn func(chunkDoc) error) error {
	for {
		hits, err := r.st.Search(ctx, q)
		if err != nil {
			return err
		}
		for _, h := range hits {
			var c chunkDoc
			if err := json.Unmarshal(h.Source, &c); err != nil {
				return fmt.Errorf("decode chunk %s: %w", h.ID, err)
			}
			if err := fn(c); err != nil {
				return err
			}
		}
		if len(hits) < q.Size {
			return nil
		}
		q.SearchAfter = hits[len(hits)-1].Sort
	}
}

// recordValue finds p in a rebuilt record.
func recordValue(rec *Record, p Path) (any, bool) {
	var raw json.RawMessage
	switch p[0].Key {
	case "request":
		raw = rec.Request
	case "response":
		raw = rec.Response
	default:
		raw = rec.Meta
		v, err := decodeValue(raw)
		if err != nil {
			return nil, false
		}
		return p.lookup(v)
	}
	if raw == nil {
		return nil, false
	}
	v, err := decodeValue(raw)
	if err != nil {
		return nil, false
	}
	return p[1:].lookup(v)
}

func valueBytes(v any) []byte {
	if s, ok := v.(string); ok {
		return []byte(s)
	}
	b, _ := marshal(v)
	return b
}

func sha256Sum(b []byte) []byte {
	h := sha256.Sum256(b)
	return h[:]
}
