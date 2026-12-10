package frontend

import (
	"bytes"
	"io"
	"net"
	"net/http"
	"net/netip"
	"strconv"
	"strings"
	"time"

	"github.com/robcowart/aiproxy/pkg/backend"
	"github.com/robcowart/aiproxy/pkg/reqlog"
)

// RequestLog receives every captured request and response. *reqlog.Sink implements it.
type RequestLog interface {
	// Wants reports whether requests to route are logged.
	Wants(route string) bool
	// Bodies reports whether request and response bodies are captured.
	Bodies() bool
	// Log takes the entry. It must not block.
	Log(e *reqlog.Entry)
}

// SetRequestLog turns on request logging for the API handler. Call it before serving.
func (f *Frontend) SetRequestLog(l RequestLog) { f.reqlog = l }

// captured is what the request log needs from one request, filled by the middleware and the handlers.
type captured struct {
	eventID string
	route   string
	bodies  bool

	reqBody   bytes.Buffer
	reqBytes  int64
	respBody  bytes.Buffer
	firstByte time.Time

	pool      *backend.Pool
	instance  string
	attempts  []reqlog.Attempt
	overrides map[string]any
	reasoning map[int]string
}

func (c *captured) response(b []byte) {
	if len(b) == 0 {
		return
	}
	if c.firstByte.IsZero() && b[0] != ':' {
		c.firstByte = time.Now()
	}
	if c.bodies {
		c.respBody.Write(b)
	}
}

// captureBody counts, and with bodies on copies, what the handler reads from the request body.
type captureBody struct {
	io.ReadCloser
	c *captured
}

func (b *captureBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.c.reqBytes += int64(n)
	if b.c.bodies {
		b.c.reqBody.Write(p[:n])
	}
	return n, err
}

func captureOf(w http.ResponseWriter) *captured {
	if rr, ok := w.(*respRecorder); ok {
		return rr.capture
	}
	return nil
}

// noteTarget records the pool and instance that answered.
func noteTarget(w http.ResponseWriter, pool *backend.Pool, inst *backend.Instance) {
	c := captureOf(w)
	if c == nil {
		return
	}
	c.pool = pool
	c.instance = ""
	if inst != nil {
		c.instance = inst.URL
	}
}

// noteOverrides records the pool parameters applied to the request.
func noteOverrides(w http.ResponseWriter, pool *backend.Pool) {
	if c := captureOf(w); c != nil && len(pool.Parameters) > 0 {
		c.overrides = pool.Parameters
	}
}

// noteAttempt records one model tried for a chat request.
func noteAttempt(w http.ResponseWriter, a reqlog.Attempt) {
	if c := captureOf(w); c != nil {
		c.attempts = append(c.attempts, a)
	}
}

// noteExcludedReasoning records reasoning removed from the response because the client excluded it, so the request
// log still has it.
func noteExcludedReasoning(w http.ResponseWriter, choice int, text string) {
	c := captureOf(w)
	if c == nil || text == "" || !c.bodies {
		return
	}
	if c.reasoning == nil {
		c.reasoning = map[int]string{}
	}
	c.reasoning[choice] += text
}

// routeName maps a request path to the route name used in request_log.routes.
func routeName(path string) string {
	switch path {
	case "/infill":
		return "infill"
	case "/tokenize":
		return "tokenize"
	case "/detokenize":
		return "detokenize"
	case "/apply-template":
		return "apply_template"
	case "/props":
		return "props"
	}
	rest, prefixed := strings.CutPrefix(path, "/api/v1")
	if !prefixed {
		rest, prefixed = strings.CutPrefix(path, "/v1")
	}
	switch {
	case rest == "/chat/completions":
		return "chat_completions"
	case rest == "/completions" && prefixed:
		return "completions"
	case rest == "/embeddings":
		return "embeddings"
	case rest == "/rerank" || rest == "/reranking":
		return "rerank"
	case rest == "/models" || strings.HasPrefix(rest, "/models/"):
		return "models"
	}
	return "other"
}

// clientAddr returns the client and the TCP peer. When the peer is a trusted proxy, the client is the rightmost
// X-Forwarded-For address that is not a trusted proxy, and its port is unknown.
func (f *Frontend) clientAddr(r *http.Request) (clientIP string, clientPort int, srcIP string, srcPort int) {
	host, port, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	srcIP = host
	srcPort, _ = strconv.Atoi(port)
	clientIP, clientPort = srcIP, srcPort
	peer, err := netip.ParseAddr(host)
	if err != nil || !f.trusted(peer) {
		return
	}
	var hops []string
	for _, v := range r.Header.Values("X-Forwarded-For") {
		for _, h := range strings.Split(v, ",") {
			if h = strings.TrimSpace(h); h != "" {
				hops = append(hops, h)
			}
		}
	}
	for i := len(hops) - 1; i >= 0; i-- {
		a, err := netip.ParseAddr(hops[i])
		if err != nil {
			return
		}
		clientIP, clientPort = a.Unmap().String(), 0
		if !f.trusted(a) {
			return
		}
	}
	return
}

func (f *Frontend) trusted(a netip.Addr) bool {
	a = a.Unmap()
	for _, p := range f.trustedProxies {
		if p.Contains(a) {
			return true
		}
	}
	return false
}

func (f *Frontend) buildEntry(r *http.Request, rw *respRecorder, c *captured, requestID string, start, end time.Time) *reqlog.Entry {
	e := &reqlog.Entry{
		EventID:           c.eventID,
		Start:             start,
		End:               end,
		FirstByte:         c.firstByte,
		RequestID:         requestID,
		SessionID:         r.Header.Get("X-Session-Id"),
		Method:            r.Method,
		Path:              r.URL.Path,
		Query:             r.URL.RawQuery,
		UserAgent:         r.UserAgent(),
		Route:             c.route,
		Instance:          c.instance,
		Status:            rw.status,
		RequestBytes:      c.reqBytes,
		ResponseBytes:     int64(rw.bytes),
		ResponseType:      rw.Header().Get("Content-Type"),
		Usage:             rw.usage,
		Attempts:          c.attempts,
		Overrides:         c.overrides,
		ExcludedReasoning: c.reasoning,
		Bodies:            c.bodies,
	}
	e.Stream = strings.HasPrefix(e.ResponseType, "text/event-stream")
	e.ClientIP, e.ClientPort, e.SourceIP, e.SourcePort = f.clientAddr(r)
	if c.pool != nil {
		e.Model, e.Pool, e.Schema = c.pool.Model, c.pool.Model, string(c.pool.Schema)
	}
	if c.bodies {
		e.RequestBody = c.reqBody.Bytes()
		e.ResponseBody = c.respBody.Bytes()
	}
	return e
}
