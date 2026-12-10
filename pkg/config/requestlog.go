package config

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

// RequestLogConfig configures logging of every request and response to Elasticsearch or OpenSearch.
type RequestLogConfig struct {
	Enabled bool `koanf:"enabled"`
	// Output is elasticsearch or opensearch.
	Output    string            `koanf:"output"`
	Addresses []string          `koanf:"addresses"`
	Username  string            `koanf:"username"`
	Password  string            `koanf:"password"`
	APIKey    string            `koanf:"api_key"`  // elasticsearch only
	CloudID   string            `koanf:"cloud_id"` // elasticsearch only
	TLS       InstanceTLSConfig `koanf:"tls"`
	AWS       AWSConfig         `koanf:"aws"` // opensearch only
	// Reader holds credentials for reading logged requests back. Empty fields use the writer credentials.
	Reader ReaderCredentials `koanf:"reader"`

	// Index is the data stream for request documents. Chunks go to <index>-chunks.
	Index    string              `koanf:"index"`
	Template IndexTemplateConfig `koanf:"template"`
	Policy   PolicyConfig        `koanf:"policy"`

	// Bodies is full (request and response bodies) or metadata (no bodies).
	Bodies string `koanf:"bodies"`
	// Media is keep (base64 media stored in chunks) or digest (only MIME type, size and sha256).
	Media string `koanf:"media"`
	// Routes lists the routes that are logged.
	Routes []string `koanf:"routes"`

	MainDocumentBytes int `koanf:"main_document_bytes"`
	TextChunkBytes    int `koanf:"text_chunk_bytes"`
	RawChunkBytes     int `koanf:"raw_chunk_bytes"`
	QueueBytes        int `koanf:"queue_bytes"`

	Bulk BulkConfig `koanf:"bulk"`
}

// AWSConfig turns on AWS SigV4 signing for Amazon OpenSearch Service.
type AWSConfig struct {
	Enabled bool   `koanf:"enabled"`
	Region  string `koanf:"region"`
	// Service is es for managed domains and aoss for OpenSearch Serverless.
	Service string `koanf:"service"`
}

// ReaderCredentials are the credentials used to read logged requests.
type ReaderCredentials struct {
	Username string `koanf:"username"`
	Password string `koanf:"password"`
	APIKey   string `koanf:"api_key"`
}

// IndexTemplateConfig controls the index templates aiproxy installs.
type IndexTemplateConfig struct {
	// Overwrite is never, always or if_newer (replace only a template with a lower version).
	Overwrite string `koanf:"overwrite"`
	// File and ChunksFile replace the built-in templates. They may use {{.Index}}, {{.ChunksIndex}}, {{.Policy}} and
	// {{.Version}}.
	File       string `koanf:"file"`
	ChunksFile string `koanf:"chunks_file"`
}

// PolicyConfig controls the ILM (Elasticsearch) or ISM (OpenSearch) policy aiproxy installs.
type PolicyConfig struct {
	// Enabled defaults to true.
	Enabled       *bool  `koanf:"enabled"`
	Name          string `koanf:"name"`
	Overwrite     string `koanf:"overwrite"`
	File          string `koanf:"file"`
	RetentionDays int    `koanf:"retention_days"`
}

// IsEnabled reports whether the policy is installed and referenced.
func (p PolicyConfig) IsEnabled() bool { return p.Enabled == nil || *p.Enabled }

// BulkConfig controls how documents are batched.
type BulkConfig struct {
	FlushBytes int `koanf:"flush_bytes"`
	// FlushInterval is the longest time in seconds a document waits before it is sent.
	FlushInterval int `koanf:"flush_interval"`
}

// FlushIntervalDuration returns the flush interval as a duration.
func (b BulkConfig) FlushIntervalDuration() time.Duration {
	return time.Duration(b.FlushInterval) * time.Second
}

// Request log routes. Names follow the access log and metrics endpoint labels.
var requestLogRoutes = []string{
	"chat_completions", "completions", "embeddings", "rerank", "infill",
	"tokenize", "detokenize", "apply_template", "props", "models", "other",
}

var defaultRequestLogRoutes = []string{"chat_completions", "completions", "embeddings", "rerank", "infill"}

const (
	defaultMainDocumentBytes = 1 << 20
	defaultTextChunkBytes    = 256 << 10
	defaultRawChunkBytes     = 1 << 20
	defaultQueueBytes        = 256 << 20
	defaultFlushBytes        = 5 << 20
	defaultFlushInterval     = 5
	defaultRetentionDays     = 30
)

func (r *RequestLogConfig) validate() error {
	if !r.Enabled {
		return nil
	}
	switch r.Output {
	case "elasticsearch", "opensearch":
	case "":
		return errors.New("request_log.output is required (elasticsearch or opensearch)")
	default:
		return fmt.Errorf("request_log.output: unknown output %q (expected elasticsearch|opensearch)", r.Output)
	}
	if len(r.Addresses) == 0 && r.CloudID == "" {
		return errors.New("request_log.addresses is required")
	}
	if r.Output == "opensearch" && (r.APIKey != "" || r.CloudID != "" || r.Reader.APIKey != "") {
		return errors.New("request_log.api_key and request_log.cloud_id are only supported with output elasticsearch")
	}
	if r.AWS.Enabled {
		if r.Output != "opensearch" {
			return errors.New("request_log.aws is only supported with output opensearch")
		}
		if r.AWS.Region == "" {
			return errors.New("request_log.aws.region is required when aws.enabled is true")
		}
		if r.AWS.Service == "" {
			r.AWS.Service = "es"
		}
		if r.AWS.Service != "es" && r.AWS.Service != "aoss" {
			return fmt.Errorf("request_log.aws.service: unknown service %q (expected es|aoss)", r.AWS.Service)
		}
		if r.Username != "" || r.Password != "" {
			return errors.New("request_log.username and password cannot be used with aws.enabled")
		}
	}

	if r.Index == "" {
		r.Index = "aiproxy-requests"
	}
	if r.Index != strings.ToLower(r.Index) || strings.ContainsAny(r.Index, ` "*\<|,>/?#:`) || strings.HasPrefix(r.Index, "-") || strings.HasPrefix(r.Index, "_") {
		return fmt.Errorf("request_log.index: %q is not a valid data stream name", r.Index)
	}
	for _, o := range []*string{&r.Template.Overwrite, &r.Policy.Overwrite} {
		if *o == "" {
			*o = "if_newer"
		}
		switch *o {
		case "never", "always", "if_newer":
		default:
			return fmt.Errorf("request_log: unknown overwrite mode %q (expected never|always|if_newer)", *o)
		}
	}
	if r.Policy.Name == "" {
		r.Policy.Name = r.Index
	}
	if r.Policy.RetentionDays == 0 {
		r.Policy.RetentionDays = defaultRetentionDays
	}
	if r.Policy.RetentionDays < 1 {
		return errors.New("request_log.policy.retention_days must be >= 1")
	}

	if r.Bodies == "" {
		r.Bodies = "full"
	}
	if r.Bodies != "full" && r.Bodies != "metadata" {
		return fmt.Errorf("request_log.bodies: unknown value %q (expected full|metadata)", r.Bodies)
	}
	if r.Media == "" {
		r.Media = "keep"
	}
	if r.Media != "keep" && r.Media != "digest" {
		return fmt.Errorf("request_log.media: unknown value %q (expected keep|digest)", r.Media)
	}
	if len(r.Routes) == 0 {
		r.Routes = slices.Clone(defaultRequestLogRoutes)
	}
	for _, rt := range r.Routes {
		if !slices.Contains(requestLogRoutes, rt) {
			return fmt.Errorf("request_log.routes: unknown route %q (expected %s)", rt, strings.Join(requestLogRoutes, "|"))
		}
	}

	sizes := []struct {
		name     string
		v        *int
		def      int
		min, max int
	}{
		{"main_document_bytes", &r.MainDocumentBytes, defaultMainDocumentBytes, 64 << 10, 8 << 20},
		{"text_chunk_bytes", &r.TextChunkBytes, defaultTextChunkBytes, 16 << 10, 1 << 20},
		{"raw_chunk_bytes", &r.RawChunkBytes, defaultRawChunkBytes, 64 << 10, 4 << 20},
		{"queue_bytes", &r.QueueBytes, defaultQueueBytes, 16 << 20, math.MaxInt},
		{"bulk.flush_bytes", &r.Bulk.FlushBytes, defaultFlushBytes, 64 << 10, 100 << 20},
	}
	for _, s := range sizes {
		if *s.v == 0 {
			*s.v = s.def
		}
		if *s.v < s.min || *s.v > s.max {
			return fmt.Errorf("request_log.%s must be between %d and %d", s.name, s.min, s.max)
		}
	}
	if r.Bulk.FlushInterval == 0 {
		r.Bulk.FlushInterval = defaultFlushInterval
	}
	if r.Bulk.FlushInterval < 1 {
		return errors.New("request_log.bulk.flush_interval must be >= 1")
	}
	return nil
}

func (r RequestLogConfig) redacted() map[string]any {
	if !r.Enabled {
		return map[string]any{"enabled": false}
	}
	return map[string]any{
		"enabled":             true,
		"output":              r.Output,
		"addresses":           r.Addresses,
		"username":            r.Username,
		"password":            redact(r.Password),
		"api_key":             redact(r.APIKey),
		"cloud_id":            r.CloudID,
		"tls":                 r.TLS,
		"aws":                 r.AWS,
		"reader":              map[string]any{"username": r.Reader.Username, "password": redact(r.Reader.Password), "api_key": redact(r.Reader.APIKey)},
		"index":               r.Index,
		"template":            r.Template,
		"policy":              map[string]any{"enabled": r.Policy.IsEnabled(), "name": r.Policy.Name, "overwrite": r.Policy.Overwrite, "file": r.Policy.File, "retention_days": r.Policy.RetentionDays},
		"bodies":              r.Bodies,
		"media":               r.Media,
		"routes":              r.Routes,
		"main_document_bytes": r.MainDocumentBytes,
		"text_chunk_bytes":    r.TextChunkBytes,
		"raw_chunk_bytes":     r.RawChunkBytes,
		"queue_bytes":         r.QueueBytes,
		"bulk":                r.Bulk,
	}
}
