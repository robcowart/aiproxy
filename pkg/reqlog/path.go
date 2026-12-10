package reqlog

import (
	"fmt"
	"strconv"
	"strings"
)

// Path addresses one value in a decoded JSON document, such as request.messages[3].content. Keys that contain '.',
// '[', ']' or '\' are written with a backslash before those characters.
type Path []PathSeg

// PathSeg is one step of a Path: an object key, or an array index when IsIndex is set.
type PathSeg struct {
	Key     string
	Index   int
	IsIndex bool
}

// Key appends an object key to p and returns the new path. p itself is not changed.
func (p Path) Key(k string) Path {
	return append(p[:len(p):len(p)], PathSeg{Key: k})
}

// Index appends an array index to p and returns the new path. p itself is not changed.
func (p Path) Index(i int) Path {
	return append(p[:len(p):len(p)], PathSeg{Index: i, IsIndex: true})
}

func (p Path) String() string {
	var b strings.Builder
	for i, s := range p {
		if s.IsIndex {
			b.WriteByte('[')
			b.WriteString(strconv.Itoa(s.Index))
			b.WriteByte(']')
			continue
		}
		if i > 0 {
			b.WriteByte('.')
		}
		for _, c := range []byte(s.Key) {
			switch c {
			case '.', '[', ']', '\\':
				b.WriteByte('\\')
			}
			b.WriteByte(c)
		}
	}
	return b.String()
}

// ParsePath reads a path written by Path.String.
func ParsePath(s string) (Path, error) {
	var p Path
	var key strings.Builder
	haveKey := false
	flush := func() {
		if haveKey {
			p = append(p, PathSeg{Key: key.String()})
		}
		key.Reset()
		haveKey = false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch c {
		case '\\':
			if i+1 >= len(s) {
				return nil, fmt.Errorf("path %q: trailing backslash", s)
			}
			i++
			key.WriteByte(s[i])
			haveKey = true
		case '.':
			flush()
		case '[':
			flush()
			end := strings.IndexByte(s[i:], ']')
			if end < 0 {
				return nil, fmt.Errorf("path %q: unclosed '['", s)
			}
			n, err := strconv.Atoi(s[i+1 : i+end])
			if err != nil || n < 0 {
				return nil, fmt.Errorf("path %q: bad index %q", s, s[i+1:i+end])
			}
			p = append(p, PathSeg{Index: n, IsIndex: true})
			i += end
		default:
			key.WriteByte(c)
			haveKey = true
		}
	}
	flush()
	if len(p) == 0 {
		return nil, fmt.Errorf("path %q: empty", s)
	}
	return p, nil
}

// lookup returns the value at p inside root.
func (p Path) lookup(root any) (any, bool) {
	cur := root
	for _, s := range p {
		if s.IsIndex {
			arr, ok := cur.([]any)
			if !ok || s.Index >= len(arr) {
				return nil, false
			}
			cur = arr[s.Index]
			continue
		}
		obj, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		if cur, ok = obj[s.Key]; !ok {
			return nil, false
		}
	}
	return cur, true
}

// set replaces the value at p inside root. The parent of p must exist.
func (p Path) set(root any, v any) error {
	if len(p) == 0 {
		return fmt.Errorf("set: empty path")
	}
	parent, ok := p[:len(p)-1].lookup(root)
	if !ok {
		return fmt.Errorf("set %s: parent not found", p)
	}
	last := p[len(p)-1]
	if last.IsIndex {
		arr, ok := parent.([]any)
		if !ok || last.Index >= len(arr) {
			return fmt.Errorf("set %s: index out of range", p)
		}
		arr[last.Index] = v
		return nil
	}
	obj, ok := parent.(map[string]any)
	if !ok {
		return fmt.Errorf("set %s: parent is not an object", p)
	}
	obj[last.Key] = v
	return nil
}

// del removes the object key at p inside root. Array elements are not removed.
func (p Path) del(root any) {
	if len(p) == 0 || p[len(p)-1].IsIndex {
		return
	}
	v, _ := p[:len(p)-1].lookup(root)
	if parent, ok := v.(map[string]any); ok {
		delete(parent, p[len(p)-1].Key)
	}
}
