package reqlog

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// Record is one logged exchange, rebuilt from its main document and chunks.
type Record struct {
	EventID string
	// Meta is the main document without request and response: @timestamp, client, http, aiproxy and so on. A body
	// that was not a JSON object is in aiproxy.request_body or aiproxy.response_body.
	Meta     json.RawMessage
	Request  json.RawMessage
	Response json.RawMessage
	// Complete is false when a chunk is missing or a rebuilt value does not match its sha256.
	Complete bool
	// Missing lists the paths that could not be rebuilt exactly.
	Missing []string
	// Omitted lists media paths that were stored as a digest only (media: digest).
	Omitted []string
}

// rebuild undoes the manifest of a main document. chunks may be in any order. With inlineMedia unset, media
// references are left in place and media chunks are not needed.
func rebuild(main []byte, chunks []chunkDoc, inlineMedia bool) (*Record, error) {
	doc, err := decodeObject(main)
	if err != nil {
		return nil, fmt.Errorf("decode main document: %w", err)
	}
	ap := objAt(doc, "aiproxy")
	var manifest []manifestEntry
	if raw, ok := ap["manifest"]; ok {
		b, err := marshal(raw)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(b, &manifest); err != nil {
			return nil, fmt.Errorf("decode manifest: %w", err)
		}
	}
	byPath := map[string][]chunkDoc{}
	for _, c := range chunks {
		byPath[c.Chunk.Path] = append(byPath[c.Chunk.Path], c)
	}

	rec := &Record{}
	rec.EventID, _ = objAt(doc, "event")["id"].(string)
	missing := func(e manifestEntry) { rec.Missing = append(rec.Missing, e.Path) }
	for i := len(manifest) - 1; i >= 0; i-- {
		e := manifest[i]
		p, err := ParsePath(e.Path)
		if err != nil {
			missing(e)
			continue
		}
		switch e.Op {
		case opText:
			cur, _ := p.lookup(doc)
			preview, _ := cur.(string)
			full, ok := joinChunks(preview, byPath[e.Path], e.Chunks)
			_ = p.set(doc, full)
			if !ok || !matches(full, e) {
				missing(e)
			}
		case opMedia:
			if !inlineMedia {
				continue
			}
			full, ok := joinChunks("", byPath[e.Path], e.Chunks)
			if !ok || !matches(full, e) {
				missing(e)
				continue
			}
			_ = p.set(doc, full)
		case opJSON:
			full, ok := joinChunks("", byPath[e.Path], e.Chunks)
			if !ok || !matches(full, e) {
				missing(e)
				continue
			}
			v, err := decodeValue([]byte(full))
			if err != nil {
				missing(e)
				continue
			}
			_ = p.set(doc, v)
		case opOmitted:
			rec.Omitted = append(rec.Omitted, e.Path)
		case opStringify:
			to, err := ParsePath(e.To)
			if err != nil {
				missing(e)
				continue
			}
			cur, _ := to.lookup(doc)
			s, _ := cur.(string)
			v, err := decodeValue([]byte(s))
			if err != nil {
				missing(e)
				continue
			}
			_ = p.set(doc, v)
			if e.To != e.Path {
				to.del(doc)
			}
		case opNormalize:
			if !restoreParts(doc, p, e.Lens) {
				missing(e)
			}
		default:
			missing(e)
		}
	}

	rec.Complete = len(rec.Missing) == 0
	for _, k := range []string{"request", "response"} {
		v, ok := doc[k]
		if !ok {
			continue
		}
		b, err := marshal(v)
		if err != nil {
			return nil, err
		}
		if k == "request" {
			rec.Request = b
		} else {
			rec.Response = b
		}
		delete(doc, k)
	}
	if rec.Meta, err = marshal(doc); err != nil {
		return nil, err
	}
	return rec, nil
}

// joinChunks appends the chunks, ordered by seq, to prefix. It reports whether seq 1..count are all present.
func joinChunks(prefix string, chunks []chunkDoc, count int) (string, bool) {
	sort.Slice(chunks, func(i, j int) bool { return chunks[i].Chunk.Seq < chunks[j].Chunk.Seq })
	var b strings.Builder
	b.WriteString(prefix)
	want := 1
	for _, c := range chunks {
		if c.Chunk.Seq != want {
			continue
		}
		if c.Chunk.Encoding == opText {
			b.WriteString(c.Text)
		} else {
			b.WriteString(c.Raw)
		}
		want++
	}
	return b.String(), want == count+1
}

func matches(full string, e manifestEntry) bool {
	return len(full) == e.Bytes && sha256Hex(full) == e.SHA256
}

// restoreParts undoes normalizeMessages for the content value at p.
func restoreParts(doc map[string]any, p Path, lens []int) bool {
	if len(p) == 0 || p[len(p)-1].IsIndex {
		return false
	}
	parentV, _ := p[:len(p)-1].lookup(doc)
	msg, ok := parentV.(map[string]any)
	if !ok {
		return false
	}
	key := p[len(p)-1].Key
	parts, ok := msg[key+partsSuffix].([]any)
	if !ok {
		return false
	}
	joined, _ := msg[key].(string)
	off, li := 0, 0
	for _, part := range parts {
		if _, ok := textPart(part); !ok {
			continue
		}
		if li >= len(lens) || off+lens[li] > len(joined) {
			return false
		}
		part.(map[string]any)["text"] = joined[off : off+lens[li]]
		off += lens[li] + 1
		li++
	}
	msg[key] = parts
	delete(msg, key+partsSuffix)
	return li == len(lens)
}

// decodeValue decodes JSON keeping numbers as json.Number, so they are written back unchanged.
func decodeValue(b []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("trailing data after JSON value")
	}
	return v, nil
}

func decodeObject(b []byte) (map[string]any, error) {
	v, err := decodeValue(b)
	if err != nil {
		return nil, err
	}
	m, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("not a JSON object")
	}
	return m, nil
}
