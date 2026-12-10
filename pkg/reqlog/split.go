package reqlog

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// MediaMode selects what happens to base64 media (images, audio, video) found in request and response bodies.
type MediaMode string

const (
	// MediaKeep stores media in chunk documents, so it can be rebuilt.
	MediaKeep MediaMode = "keep"
	// MediaDigest stores only the MIME type, size and sha256 of media.
	MediaDigest MediaMode = "digest"
)

// Limits are the size budgets used to split a document.
type Limits struct {
	MainBytes      int
	TextChunkBytes int
	RawChunkBytes  int
}

const (
	// previewBytes is how much of a chunked text value stays in the main document.
	previewBytes = 4096
	// contextBytes is how much text before a text chunk is copied into context_before, for phrase search across
	// chunk boundaries.
	contextBytes = 256
	// mediaMinBytes is the smallest media value moved out of the main document.
	mediaMinBytes = 1024
	// whitespaceWindow is how far back a text chunk boundary may move to land after whitespace.
	whitespaceWindow = 1024
	// manifestEntryBytes is the estimated JSON size of one manifest entry.
	manifestEntryBytes = 200
)

// Manifest operations. Each records one change made to the main document, so it can be undone in reverse order.
const (
	opNormalize = "normalize" // content array replaced by joined text, original in <key>_parts
	opMedia     = "base64"    // media moved to raw chunks, value replaced by a reference
	opOmitted   = "omitted"   // media replaced by a digest (media: digest)
	opStringify = "stringify" // value moved to a JSON string at To, after a mapping conflict
	opText      = "text"      // string cut to a preview, the rest in text chunks
	opJSON      = "json"      // array or object emptied, its JSON in raw chunks
)

const (
	mediaRefPrefix     = "aiproxy-chunk://"
	mediaOmittedPrefix = "aiproxy-omitted:"
	partsSuffix        = "_parts"
)

type manifestEntry struct {
	Op      string `json:"op"`
	Path    string `json:"path"`
	To      string `json:"to,omitempty"`
	Bytes   int    `json:"bytes,omitempty"`
	Chunks  int    `json:"chunks,omitempty"`
	Preview int    `json:"preview,omitempty"`
	Mime    string `json:"mime,omitempty"`
	SHA256  string `json:"sha256,omitempty"`
	Lens    []int  `json:"lens,omitempty"`
}

type chunkDoc struct {
	Timestamp     string    `json:"@timestamp"`
	Event         eventRef  `json:"event"`
	Aiproxy       chunkMeta `json:"aiproxy"`
	Chunk         chunkInfo `json:"chunk"`
	Text          string    `json:"text,omitempty"`
	ContextBefore string    `json:"context_before,omitempty"`
	Raw           string    `json:"raw,omitempty"`
}

type eventRef struct {
	ID string `json:"id"`
}

type chunkMeta struct {
	RequestID string `json:"request_id,omitempty"`
	Route     string `json:"route,omitempty"`
	Pool      string `json:"pool,omitempty"`
}

type chunkInfo struct {
	Path     string `json:"path"`
	Seq      int    `json:"seq"`
	Count    int    `json:"count"`
	Offset   int    `json:"offset"`
	Bytes    int    `json:"bytes"`
	Encoding string `json:"encoding"`
}

// splitDoc is one document to write: its _id and JSON body.
type splitDoc struct {
	ID   string
	Body []byte
}

type splitResult struct {
	Main   splitDoc
	Chunks []splitDoc
}

type splitter struct {
	limits   Limits
	media    MediaMode
	eventID  string
	ts       string
	meta     chunkMeta
	doc      map[string]any
	manifest []manifestEntry
	chunks   []chunkDoc
}

// split applies the manifest operations to doc (which it changes) and returns the main document and its chunks.
// With safe set, request and response are stored as JSON strings, so no field of theirs is mapped.
func split(doc map[string]any, limits Limits, media MediaMode, safe bool) (*splitResult, error) {
	s := &splitter{limits: limits, media: media, doc: doc}
	ap := objAt(doc, "aiproxy")
	s.eventID, _ = objAt(doc, "event")["id"].(string)
	s.ts, _ = doc["@timestamp"].(string)
	s.meta.RequestID, _ = ap["request_id"].(string)
	s.meta.Route, _ = ap["route"].(string)
	s.meta.Pool, _ = ap["pool"].(string)

	s.normalizeMessages()
	s.moveMedia()
	if err := s.stringifyMixed(); err != nil {
		return nil, err
	}
	if safe {
		for _, k := range []string{"request", "response"} {
			if err := s.stringify(Path{{Key: k}}, Path{{Key: "aiproxy"}, {Key: k + "_json"}}); err != nil {
				return nil, err
			}
		}
	}
	if err := s.fit(); err != nil {
		return nil, err
	}

	ap["chunked"] = len(s.chunks) > 0
	if len(s.manifest) > 0 {
		ap["manifest"] = s.manifest
	}
	main, err := marshal(doc)
	if err != nil {
		return nil, err
	}
	res := &splitResult{Main: splitDoc{ID: s.eventID, Body: main}}
	for i := range s.chunks {
		c := &s.chunks[i]
		b, err := marshal(c)
		if err != nil {
			return nil, err
		}
		res.Chunks = append(res.Chunks, splitDoc{ID: chunkID(s.eventID, c.Chunk.Path, c.Chunk.Seq), Body: b})
	}
	return res, nil
}

// chunkID is the _id of a chunk. The path is hashed because _id is limited to 512 bytes.
func chunkID(eventID, path string, seq int) string {
	h := sha256.Sum256([]byte(path))
	return eventID + "-" + hex.EncodeToString(h[:8]) + "-" + strconv.Itoa(seq)
}

// normalizeMessages replaces each content array in request.messages with its text parts joined by "\n", so
// messages.content is always a string in the index. The array moves to content_parts with its text parts emptied.
func (s *splitter) normalizeMessages() {
	msgs, _ := objAt(s.doc, "request")["messages"].([]any)
	for i, m := range msgs {
		msg, ok := m.(map[string]any)
		if !ok {
			continue
		}
		parts, ok := msg["content"].([]any)
		if !ok {
			continue
		}
		if _, taken := msg["content"+partsSuffix]; taken {
			continue
		}
		var texts []string
		lens := []int{}
		for _, p := range parts {
			if t, ok := textPart(p); ok {
				texts = append(texts, t)
				lens = append(lens, len(t))
				p.(map[string]any)["text"] = ""
			}
		}
		msg["content"+partsSuffix] = parts
		msg["content"] = strings.Join(texts, "\n")
		p := Path{{Key: "request"}, {Key: "messages"}}.Index(i).Key("content")
		s.manifest = append(s.manifest, manifestEntry{Op: opNormalize, Path: p.String(), Lens: lens})
	}
}

func textPart(p any) (string, bool) {
	obj, ok := p.(map[string]any)
	if !ok || obj["type"] != "text" {
		return "", false
	}
	t, ok := obj["text"].(string)
	return t, ok
}

// moveMedia finds base64 media in request and response and moves it to raw chunks, or replaces it with a digest.
func (s *splitter) moveMedia() {
	type found struct {
		path Path
		val  string
		mime string
	}
	var media []found
	for _, k := range []string{"request", "response"} {
		root, ok := s.doc[k]
		if !ok {
			continue
		}
		walk(root, Path{{Key: k}}, func(p Path, v any, parent any) {
			str, ok := v.(string)
			if !ok || len(str) < mediaMinBytes {
				return
			}
			if mime, ok := mediaMime(p, str, parent); ok {
				media = append(media, found{p, str, mime})
			}
		})
	}
	for _, m := range media {
		sum := sha256Hex(m.val)
		e := manifestEntry{Path: m.path.String(), Bytes: len(m.val), Mime: m.mime, SHA256: sum}
		if s.media == MediaDigest {
			e.Op = opOmitted
			_ = m.path.set(s.doc, mediaOmittedPrefix+"sha256:"+sum)
		} else {
			e.Op = opMedia
			e.Chunks = s.rawChunks(e.Path, m.val, opMedia)
			_ = m.path.set(s.doc, mediaRefPrefix+s.eventID+"/"+e.Path)
		}
		s.manifest = append(s.manifest, e)
	}
}

// mediaMime reports whether str at p is base64 media, and its MIME type. It knows data URLs and the data field of
// input_audio and input_video parts.
func mediaMime(p Path, str string, parent any) (string, bool) {
	if rest, ok := strings.CutPrefix(str, "data:"); ok {
		head := rest[:min(len(rest), 256)]
		if i := strings.IndexByte(head, ','); i >= 0 && strings.HasSuffix(head[:i], ";base64") {
			mime, _, _ := strings.Cut(head[:i], ";")
			return mime, true
		}
		return "", false
	}
	if len(p) < 2 || p[len(p)-1].Key != "data" {
		return "", false
	}
	var kind string
	switch p[len(p)-2].Key {
	case "input_audio":
		kind = "audio"
	case "input_video":
		kind = "video"
	default:
		return "", false
	}
	format, _ := objOf(parent)["format"].(string)
	if format == "" {
		return kind, true
	}
	return kind + "/" + format, true
}

// stringify moves the value at from to a JSON string at to.
func (s *splitter) stringify(from, to Path) error {
	v, ok := from.lookup(s.doc)
	if !ok {
		return nil
	}
	b, err := marshal(v)
	if err != nil {
		return err
	}
	if err := to.set(s.doc, string(b)); err != nil {
		return err
	}
	if from.String() != to.String() {
		from.del(s.doc)
	}
	s.manifest = append(s.manifest, manifestEntry{Op: opStringify, Path: from.String(), To: to.String()})
	return nil
}

// mixedFields are fields that come as scalars or as objects. The index maps the scalar form.
var mixedFields = map[string][]string{
	"request":  {"tool_choice", "function_call", "logit_bias", "guided_json", "logits_processors"},
	"response": {"tokens"},
}

// stringifyMixed stores the object form of mixed fields as a JSON string in place, so one mapping fits all forms.
func (s *splitter) stringifyMixed() error {
	for top, keys := range mixedFields {
		obj := objAt(s.doc, top)
		for _, k := range keys {
			if !structured(obj[k]) {
				continue
			}
			p := Path{{Key: top}, {Key: k}}
			if err := s.stringify(p, p); err != nil {
				return err
			}
		}
	}
	return nil
}

// structured reports whether v is an object, or an array that holds objects or arrays.
func structured(v any) bool {
	switch x := v.(type) {
	case map[string]any:
		return true
	case []any:
		for _, e := range x {
			switch e.(type) {
			case map[string]any, []any:
				return true
			}
		}
	}
	return false
}

// fit moves values out of the main document until it is within limits.MainBytes. Long strings are cut first, then
// the containers in request and response.
func (s *splitter) fit() error {
	size, err := s.size()
	if err != nil || size <= s.limits.MainBytes {
		return err
	}

	type cand struct {
		path Path
		val  string
	}
	var strs []cand
	walk(any(s.doc), nil, func(p Path, v any, _ any) {
		str, ok := v.(string)
		if !ok || len(str) <= 2*previewBytes || (len(p) > 1 && p[0].Key == "aiproxy" && p[1].Key == "manifest") {
			return
		}
		strs = append(strs, cand{p, str})
	})
	sort.SliceStable(strs, func(i, j int) bool { return len(strs[i].val) > len(strs[j].val) })
	est := size
	for _, c := range strs {
		s.chunkText(c.path, c.val)
		est -= jsonStringLen(c.val) - jsonStringLen(c.val[:s.manifest[len(s.manifest)-1].Preview]) - manifestEntryBytes
		if est > s.limits.MainBytes {
			continue
		}
		if size, err = s.size(); err != nil || size <= s.limits.MainBytes {
			return err
		}
		est = size
	}

	for {
		if size, err = s.size(); err != nil || size <= s.limits.MainBytes {
			return err
		}
		excess := size - s.limits.MainBytes
		var best Path
		bestSize := 0
		for _, k := range []string{"request", "response"} {
			root, ok := s.doc[k]
			if !ok {
				continue
			}
			walk(root, Path{{Key: k}}, func(p Path, v any, _ any) {
				if isEmptyContainer(v) {
					return
				}
				n := estimateLen(v)
				switch {
				case best == nil:
				case bestSize >= excess && n >= excess && n < bestSize:
				case bestSize < excess && n > bestSize:
				default:
					return
				}
				best, bestSize = p, n
			})
		}
		if best == nil {
			return nil
		}
		if err := s.chunkJSON(best); err != nil {
			return err
		}
	}
}

func (s *splitter) size() (int, error) {
	ap := objAt(s.doc, "aiproxy")
	ap["manifest"] = s.manifest
	b, err := marshal(s.doc)
	delete(ap, "manifest")
	return len(b), err
}

// chunkText keeps a preview of str at p and writes the rest as text chunks.
func (s *splitter) chunkText(p Path, str string) {
	ps := p.String()
	preview := cutText(str, 0, previewBytes, true)
	_ = p.set(s.doc, str[:preview])
	seq := 0
	for off := preview; off < len(str); {
		end := cutText(str, off, s.limits.TextChunkBytes, true)
		seq++
		s.chunks = append(s.chunks, chunkDoc{
			Chunk:         chunkInfo{Path: ps, Seq: seq, Offset: off, Bytes: end - off, Encoding: opText},
			Text:          str[off:end],
			ContextBefore: str[cutBack(str, off, contextBytes):off],
		})
		off = end
	}
	s.finishChunks(ps, seq)
	s.manifest = append(s.manifest, manifestEntry{Op: opText, Path: ps, Bytes: len(str), Chunks: seq, Preview: preview, SHA256: sha256Hex(str)})
}

// chunkJSON empties the container at p and writes its JSON as raw chunks.
func (s *splitter) chunkJSON(p Path) error {
	v, _ := p.lookup(s.doc)
	b, err := marshal(v)
	if err != nil {
		return err
	}
	str := string(b)
	var empty any = map[string]any{}
	if _, ok := v.([]any); ok {
		empty = []any{}
	}
	if err := p.set(s.doc, empty); err != nil {
		return err
	}
	ps := p.String()
	n := s.rawChunks(ps, str, opJSON)
	s.manifest = append(s.manifest, manifestEntry{Op: opJSON, Path: ps, Bytes: len(str), Chunks: n, SHA256: sha256Hex(str)})
	return nil
}

// rawChunks writes str as unindexed chunks numbered from 1 and returns how many there are.
func (s *splitter) rawChunks(path, str, encoding string) int {
	seq := 0
	for off := 0; off < len(str); {
		end := cutText(str, off, s.limits.RawChunkBytes, false)
		seq++
		s.chunks = append(s.chunks, chunkDoc{
			Chunk: chunkInfo{Path: path, Seq: seq, Offset: off, Bytes: end - off, Encoding: encoding},
			Raw:   str[off:end],
		})
		off = end
	}
	s.finishChunks(path, seq)
	return seq
}

// finishChunks fills the fields shared by the last n chunks of path.
func (s *splitter) finishChunks(path string, n int) {
	for i := len(s.chunks) - n; i < len(s.chunks); i++ {
		c := &s.chunks[i]
		c.Timestamp = s.ts
		c.Event.ID = s.eventID
		c.Aiproxy = s.meta
		c.Chunk.Count = n
	}
}

// cutText returns the end of a piece of str that starts at start and has at most limit bytes. The end is on a rune
// boundary and, with preferSpace, just after whitespace when there is some near the end.
func cutText(str string, start, limit int, preferSpace bool) int {
	end := start + limit
	if end >= len(str) {
		return len(str)
	}
	for end > start && !utf8.RuneStart(str[end]) {
		end--
	}
	if end == start {
		end = start + limit
		for end < len(str) && !utf8.RuneStart(str[end]) {
			end++
		}
		return end
	}
	if preferSpace {
		from := max(start, end-whitespaceWindow)
		if i := strings.LastIndexAny(str[from:end], " \n\t"); i >= 0 && from+i+1 > start {
			end = from + i + 1
		}
	}
	return end
}

// cutBack returns a rune boundary at most n bytes before end.
func cutBack(str string, end, n int) int {
	start := max(0, end-n)
	for start < end && !utf8.RuneStart(str[start]) {
		start++
	}
	return start
}

// walk calls fn for every value in v, depth first, parents before children. parent is the containing object or
// array, nil for v itself.
func walk(v any, p Path, fn func(p Path, v any, parent any)) {
	var rec func(v any, p Path, parent any)
	rec = func(v any, p Path, parent any) {
		fn(p, v, parent)
		switch t := v.(type) {
		case map[string]any:
			keys := make([]string, 0, len(t))
			for k := range t {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				rec(t[k], p.Key(k), t)
			}
		case []any:
			for i, e := range t {
				rec(e, p.Index(i), t)
			}
		}
	}
	rec(v, p, nil)
}

func isEmptyContainer(v any) bool {
	switch t := v.(type) {
	case map[string]any:
		return len(t) == 0
	case []any:
		return len(t) == 0
	}
	return true
}

// estimateLen is close to the length of v marshalled as JSON, without marshalling it.
func estimateLen(v any) int {
	switch t := v.(type) {
	case string:
		return jsonStringLen(t)
	case json.Number:
		return len(t)
	case map[string]any:
		n := 2
		for k, e := range t {
			n += jsonStringLen(k) + 2 + estimateLen(e)
		}
		return n
	case []any:
		n := 2
		for _, e := range t {
			n += estimateLen(e) + 1
		}
		return n
	case bool:
		return 5
	case nil:
		return 4
	}
	return 8
}

func jsonStringLen(s string) int {
	n := 2
	for i := 0; i < len(s); i++ {
		switch c := s[i]; {
		case c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t':
			n += 2
		case c < 0x20:
			n += 6
		default:
			n++
		}
	}
	return n
}

func objAt(doc map[string]any, key string) map[string]any {
	m, ok := doc[key].(map[string]any)
	if !ok {
		m = map[string]any{}
		doc[key] = m
	}
	return m
}

func objOf(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func sha256Hex(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// marshal encodes v as JSON without HTML escaping and without a trailing newline.
func marshal(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}
