package frontend

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"
)

// sseWriter writes an SSE response. The handler and the keepalive goroutine share it, so every write takes mu.
// Headers are sent on the first write, so an error found before then can still use a normal HTTP status.
type sseWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher

	mu     sync.Mutex
	open   bool
	closed bool
	last   time.Time

	stop chan struct{}
	wg   sync.WaitGroup
}

func newSSEWriter(w http.ResponseWriter) (*sseWriter, bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		return nil, false
	}
	return &sseWriter{w: w, flusher: flusher, last: time.Now()}, true
}

func (s *sseWriter) openLocked() {
	if s.open {
		return
	}
	s.open = true
	h := s.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	s.w.WriteHeader(http.StatusOK)
}

func (s *sseWriter) writeRaw(frame string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.openLocked()
	_, _ = io.WriteString(s.w, frame)
	s.flusher.Flush()
	s.last = time.Now()
}

func (s *sseWriter) data(b []byte) { s.writeRaw(fmt.Sprintf("data: %s\n\n", b)) }

// beforeOpen runs fn and ends the stream if no SSE bytes were sent yet. It reports whether fn ran.
func (s *sseWriter) beforeOpen(fn func()) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.open || s.closed {
		return false
	}
	s.closed = true
	fn()
	return true
}

// keepalive sends an SSE comment whenever nothing was written for interval. Comments are ignored by SSE clients but
// keep proxies and clients from closing an idle connection while the backend reads a long prompt.
func (s *sseWriter) keepalive(interval time.Duration) {
	if interval <= 0 {
		return
	}
	s.stop = make(chan struct{})
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		t := time.NewTicker(max(interval/4, 10*time.Millisecond))
		defer t.Stop()
		for {
			select {
			case <-s.stop:
				return
			case <-t.C:
				s.mu.Lock()
				if !s.closed && time.Since(s.last) >= interval {
					s.openLocked()
					_, _ = io.WriteString(s.w, ": keepalive\n\n")
					s.flusher.Flush()
					s.last = time.Now()
				}
				s.mu.Unlock()
			}
		}
	}()
}

func (s *sseWriter) close() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	if s.stop != nil {
		close(s.stop)
		s.wg.Wait()
	}
}

// streamMeta is the id, object, model and created time of the stream, copied onto an error chunk.
type streamMeta struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
}

// errorChunk is the last chunk of a failed stream, in the OpenRouter shape: an error object plus one choice with
// finish_reason "error". Object "text_completion" gives a completions choice, anything else a chat choice.
func errorChunk(meta streamMeta, errObj json.RawMessage) []byte {
	if meta.Created == 0 {
		meta.Created = time.Now().Unix()
	}
	choice := map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "error"}
	if meta.Object == "text_completion" {
		choice = map[string]any{"index": 0, "text": "", "finish_reason": "error"}
	} else {
		meta.Object = "chat.completion.chunk"
	}
	b, _ := json.Marshal(map[string]any{
		"id":      meta.ID,
		"object":  meta.Object,
		"created": meta.Created,
		"model":   meta.Model,
		"error":   errObj,
		"choices": []map[string]any{choice},
	})
	return b
}
