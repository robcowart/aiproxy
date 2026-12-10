package reqlog

import (
	"bytes"
	"embed"
	"encoding/json"
	"fmt"
	"os"
	"text/template"
)

// templateVersion is the version of the built-in index templates and lifecycle policies. Raise it whenever one of
// them changes, so if_newer replaces the old one.
const templateVersion = 3

//go:embed templates/*.json
var builtinTemplates embed.FS

// templateData is what the template files can use.
type templateData struct {
	Index         string
	ChunksIndex   string
	Policy        string
	Elasticsearch bool
	RetentionDays int
	Version       int
}

// Flat is the mapping for objects with arbitrary keys: flattened on Elasticsearch, flat_object on OpenSearch.
func (d templateData) Flat() string {
	if d.Elasticsearch {
		return `{"type": "flattened", "ignore_above": 8191, "depth_limit": 50}`
	}
	return `{"type": "flat_object"}`
}

// renderTemplate renders the file at path, or the built-in template name when path is empty. The result must be
// valid JSON.
func renderTemplate(name, path string, data templateData) ([]byte, error) {
	var src []byte
	var err error
	if path != "" {
		src, err = os.ReadFile(path)
	} else {
		src, err = builtinTemplates.ReadFile("templates/" + name)
	}
	if err != nil {
		return nil, fmt.Errorf("read template %s: %w", name, err)
	}
	t, err := template.New(name).Option("missingkey=error").Parse(string(src))
	if err != nil {
		return nil, fmt.Errorf("parse template %s: %w", name, err)
	}
	var out bytes.Buffer
	if err := t.Execute(&out, data); err != nil {
		return nil, fmt.Errorf("render template %s: %w", name, err)
	}
	if !json.Valid(out.Bytes()) {
		return nil, fmt.Errorf("template %s: result is not valid JSON", name)
	}
	return out.Bytes(), nil
}
