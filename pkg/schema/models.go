package schema

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

// ModelDetailer is implemented by translators whose backend reports more about a model than its models listing does.
// The frontend calls it after the listing, with the id the backend used.
type ModelDetailer interface {
	ModelDetailsRequest(backendID string) (*BackendRequest, error)
	ApplyModelDetails(info *ModelInfo, body []byte) error
}

// defaultParamKeys are the sampling parameters surfaced in default_parameters, under their llama.cpp names.
var defaultParamKeys = []string{
	"temperature", "dynatemp_range", "dynatemp_exponent", "top_k", "top_p", "min_p", "typical_p",
	"xtc_probability", "xtc_threshold", "samplers", "max_tokens",
	"repeat_last_n", "repeat_penalty", "presence_penalty", "frequency_penalty",
	"dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
}

func isDefaultParam(key string) bool {
	for _, k := range defaultParamKeys {
		if k == key {
			return true
		}
	}
	return false
}

func setDefaultParam(info *ModelInfo, key string, value any) {
	if info.DefaultParameters == nil {
		info.DefaultParameters = make(map[string]any)
	}
	info.DefaultParameters[key] = value
}

// FinishLimits copies the context length into top_provider, the way OpenRouter reports it.
func (m *ModelInfo) FinishLimits() {
	if m.ContextLength <= 0 {
		return
	}
	if m.TopProvider == nil {
		m.TopProvider = &ModelTopProvider{}
	}
	if m.TopProvider.ContextLength == 0 {
		m.TopProvider.ContextLength = m.ContextLength
	}
}

// SetInputModalities replaces the input modalities. Text is always included.
func (m *ModelInfo) SetInputModalities(inputs []string) {
	if len(inputs) == 0 {
		return
	}
	out := []string{"text"}
	for _, in := range inputs {
		if in != "text" {
			out = append(out, in)
		}
	}
	if m.Architecture == nil {
		m.Architecture = &ModelArchitecture{}
	}
	m.Architecture.InputModalities = out
}

func (m *ModelInfo) hasInputModalities() bool {
	return m.Architecture != nil && len(m.Architecture.InputModalities) > 0
}

// fillOpenAIContextLength sets ContextLength from vLLM's max_model_len or llama.cpp's meta.n_ctx when the backend
// did not send context_length itself.
func fillOpenAIContextLength(m *ModelInfo) {
	if m.ContextLength > 0 {
		return
	}
	if m.MaxModelLen > 0 {
		m.ContextLength = m.MaxModelLen
		return
	}
	if len(m.Meta) == 0 {
		return
	}
	var meta struct {
		NCtx int `json:"n_ctx"`
	}
	if json.Unmarshal(m.Meta, &meta) == nil && meta.NCtx > 0 {
		m.ContextLength = meta.NCtx
	}
}

// ModelDetailsRequest asks llama-server /props about the model. A router must not load a model just to describe it.
func (*LlamaCPPTranslator) ModelDetailsRequest(backendID string) (*BackendRequest, error) {
	path := "/props?autoload=false"
	if backendID != "" {
		path += "&model=" + url.QueryEscape(backendID)
	}
	return &BackendRequest{Method: http.MethodGet, Path: path}, nil
}

// ApplyModelDetails reads /props. Its n_ctx is per slot, so it wins over meta.n_ctx. Modalities fill in only when
// /v1/models did not report them.
func (*LlamaCPPTranslator) ApplyModelDetails(info *ModelInfo, body []byte) error {
	var props struct {
		DefaultGenerationSettings struct {
			NCtx   int            `json:"n_ctx"`
			Params map[string]any `json:"params"`
		} `json:"default_generation_settings"`
		Modalities *struct {
			Vision bool `json:"vision"`
			Audio  bool `json:"audio"`
			Video  bool `json:"video"`
		} `json:"modalities"`
	}
	if err := json.Unmarshal(body, &props); err != nil {
		return fmt.Errorf("parse props: %w", err)
	}
	if n := props.DefaultGenerationSettings.NCtx; n > 0 {
		info.ContextLength = n
	}
	for key, value := range props.DefaultGenerationSettings.Params {
		if key == "n_predict" {
			key = "max_tokens"
		}
		if isDefaultParam(key) {
			setDefaultParam(info, key, value)
		}
	}
	if m := props.Modalities; m != nil && !info.hasInputModalities() {
		inputs := []string{"text"}
		if m.Vision {
			inputs = append(inputs, "image")
		}
		if m.Audio {
			inputs = append(inputs, "audio")
		}
		if m.Video {
			inputs = append(inputs, "video")
		}
		info.SetInputModalities(inputs)
	}
	return nil
}

// ModelDetailsRequest asks Ollama /api/show about the model.
func (*OllamaTranslator) ModelDetailsRequest(backendID string) (*BackendRequest, error) {
	body, err := json.Marshal(map[string]string{"model": backendID})
	if err != nil {
		return nil, err
	}
	return &BackendRequest{Method: http.MethodPost, Path: "/api/show", Body: body}, nil
}

// ollamaParamNames maps Ollama Modelfile parameters to their llama.cpp names.
var ollamaParamNames = map[string]string{
	"temperature":       "temperature",
	"top_k":             "top_k",
	"top_p":             "top_p",
	"min_p":             "min_p",
	"typical_p":         "typical_p",
	"num_predict":       "max_tokens",
	"repeat_last_n":     "repeat_last_n",
	"repeat_penalty":    "repeat_penalty",
	"presence_penalty":  "presence_penalty",
	"frequency_penalty": "frequency_penalty",
}

// ApplyModelDetails reads /api/show. A num_ctx parameter is the configured context; without it the trained
// context_length from model_info is used.
func (*OllamaTranslator) ApplyModelDetails(info *ModelInfo, body []byte) error {
	var show struct {
		Capabilities []string       `json:"capabilities"`
		ModelInfo    map[string]any `json:"model_info"`
		Parameters   string         `json:"parameters"`
	}
	if err := json.Unmarshal(body, &show); err != nil {
		return fmt.Errorf("parse show: %w", err)
	}
	for _, line := range strings.Split(show.Parameters, "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 {
			continue
		}
		n, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		if fields[0] == "num_ctx" {
			info.ContextLength = int(n)
		} else if name, ok := ollamaParamNames[fields[0]]; ok {
			setDefaultParam(info, name, n)
		}
	}
	if info.ContextLength == 0 {
		for key, value := range show.ModelInfo {
			if n, ok := value.(float64); ok && strings.HasSuffix(key, ".context_length") && n > 0 {
				info.ContextLength = int(n)
				break
			}
		}
	}
	if len(show.Capabilities) > 0 && !info.hasInputModalities() {
		inputs := []string{"text"}
		for _, c := range show.Capabilities {
			if c == "vision" {
				inputs = append(inputs, "image")
			}
		}
		info.SetInputModalities(inputs)
	}
	return nil
}
