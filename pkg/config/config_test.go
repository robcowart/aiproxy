package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

const validYAML = `
server:
  host: '0.0.0.0'
  port: 8080
  api_key: 'supersecretclientkey'
  tls:
    enabled: false
log:
  level: 'info'
  format: 'json'
pools:
  - model: 'qwen3.5-122b'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances:
      - url: 'http://10.0.0.1:9999'
        api_key: 'backendkey1234'
    session_timeout: 300
    health_check_interval: 30
  - model: 'bge-reranker'
    endpoint: 'rerank'
    schema: 'llamacpp'
    instances:
      - url: 'http://10.0.0.2:9999'
        api_key: 'backendkey5678'
    session_timeout: 60
    health_check_interval: 15
`

func writeTempConfig(t *testing.T, body string) string {
	t.Helper()
	dir := t.TempDir()
	p := filepath.Join(dir, "config.yaml")
	assert.NoError(t, os.WriteFile(p, []byte(body), 0o600))
	return p
}

func TestLoad_Valid(t *testing.T) {
	p := writeTempConfig(t, validYAML)
	cfg, err := Load(p)
	assert.NoError(t, err)
	assert.Equal(t, 8080, cfg.Server.Port)
	assert.Equal(t, DefaultMetricsPort, cfg.Server.MetricsPort)
	assert.Equal(t, "info", cfg.Log.Level)
	assert.Equal(t, "json", cfg.Log.Format)
	assert.Len(t, cfg.Pools, 2)
	assert.Equal(t, SchemaLlamaCPP, cfg.Pools[0].Schema)
	assert.Equal(t, EndpointChatCompletions, cfg.Pools[0].Endpoint)
	assert.Equal(t, 300, cfg.Pools[0].SessionTimeout)
}

func TestLoad_LogDefaults(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.Equal(t, "info", cfg.Log.Level)
	assert.Equal(t, "json", cfg.Log.Format)
}

func TestLoad_LogConsoleFormat(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
log:
  level: 'debug'
  format: 'console'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.Equal(t, "debug", cfg.Log.Level)
	assert.Equal(t, "console", cfg.Log.Format)
}

func TestLoad_LogInvalidLevel(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
log:
  level: 'screaming'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "log.level")
}

func TestLoad_LogInvalidFormat(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
log:
  format: 'xml'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "log.format")
}

func TestLoad_EnvOverride(t *testing.T) {
	p := writeTempConfig(t, validYAML)
	t.Setenv("AIPROXY_SERVER__PORT", "9091")
	cfg, err := Load(p)
	assert.NoError(t, err)
	assert.Equal(t, 9091, cfg.Server.Port)
}

func TestLoad_MetricsPort(t *testing.T) {
	y := `
server:
  port: 8080
  metrics_port: 9091
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.Equal(t, 9091, cfg.Server.MetricsPort)
}

func TestLoad_MetricsPortCollidesWithAPIPort(t *testing.T) {
	y := `
server:
  port: 9090
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "metrics_port")
}

func TestLoad_MetricsPortInvalid(t *testing.T) {
	y := `
server:
  port: 8080
  metrics_port: 70000
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "metrics_port")
}

func TestLoad_MissingAPIKey(t *testing.T) {
	y := `
server:
  host: '0.0.0.0'
  port: 8080
log:
  level: 'info'
pools:
  - model: 'x'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances:
      - url: 'http://127.0.0.1:1'
        api_key: 'k'
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "api_key")
}

func TestLoad_DuplicateModel(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'a'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
  - model: 'a'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:2', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "duplicate")
}

func TestLoad_OllamaSchema(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'llama3.2'
    endpoint: 'chat_completions'
    schema: 'ollama'
    instances: [{ url: 'http://x:11434', api_key: 'k' }]
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.Len(t, cfg.Pools, 1)
	assert.Equal(t, SchemaOllama, cfg.Pools[0].Schema)
}

func TestLoad_InvalidSchema(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'a'
    endpoint: 'chat_completions'
    schema: 'nope'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "schema")
}

func TestLoad_InvalidURL(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'a'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'not-a-url', api_key: 'k' }]
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "url")
}

func TestLogEffective_RedactsKeys(t *testing.T) {
	core, logs := observer.New(zap.InfoLevel)
	log := zap.New(core)

	cfg, err := Load(writeTempConfig(t, validYAML))
	assert.NoError(t, err)
	cfg.LogEffective(log)

	entries := logs.All()
	assert.Len(t, entries, 1)

	j, err := json.Marshal(entries[0].ContextMap())
	assert.NoError(t, err)
	rendered := string(j)
	assert.NotContains(t, rendered, "supersecretclientkey")
	assert.NotContains(t, rendered, "backendkey1234")
	assert.NotContains(t, rendered, "backendkey5678")
	assert.Contains(t, rendered, "tkey")
	assert.Contains(t, rendered, "1234")
	assert.Contains(t, rendered, "5678")
}

func TestLoad_Parameters_LlamaCPPChat(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      temperature: 0.2
      stream: false
      stop: ['</s>', 'User:']
      mirostat: 2
      json_schema: { type: object }
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.NotEmpty(t, cfg.Pools[0].Parameters)
	assert.Equal(t, false, cfg.Pools[0].Parameters["stream"])
}

func TestLoad_Parameters_RejectedOnEmbeddings(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'e'
    endpoint: 'embeddings'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      temperature: 0.2
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "chat_completions")
}

func TestLoad_Inputs(t *testing.T) {
	pool := func(endpoint, inputs string) string {
		return `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: '` + endpoint + `'
    schema: 'vllm'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    inputs: ` + inputs + `
`
	}
	cfg, err := Load(writeTempConfig(t, pool("chat_completions", "[text, image]")))
	assert.NoError(t, err)
	assert.Equal(t, []string{"text", "image"}, cfg.Pools[0].Inputs)

	_, err = Load(writeTempConfig(t, pool("chat_completions", "[text, pictures]")))
	assert.ErrorContains(t, err, `invalid input "pictures"`)

	_, err = Load(writeTempConfig(t, pool("embeddings", "[text]")))
	assert.ErrorContains(t, err, "inputs are only supported on chat_completions pools")

	cfg, err = Load(writeTempConfig(t, pool("chat_completions", "[]\n    context_length: 32768\n    max_completion_tokens: 8192")))
	assert.NoError(t, err)
	assert.Equal(t, 32768, cfg.Pools[0].ContextLength)
	assert.Equal(t, 8192, cfg.Pools[0].MaxCompletionTokens)

	_, err = Load(writeTempConfig(t, pool("chat_completions", "[]\n    context_length: -1")))
	assert.ErrorContains(t, err, "must be >= 0")
}

func TestLoad_Parameters_LlamaCPPOnlyKeyRejectedOnOpenAI(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'openai'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      mirostat: 2
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "mirostat")
	assert.Contains(t, err.Error(), "llamacpp")
}

func TestLoad_Parameters_UnknownKey(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      bogus: 1
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "bogus")
}

func TestLoad_Parameters_TypeMismatch(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'm'
    endpoint: 'chat_completions'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      temperature: 'hot'
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "temperature")
}

func TestLoad_InfillEndpoint_LlamaCPPAccepted(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'fim'
    endpoint: 'infill'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`
	cfg, err := Load(writeTempConfig(t, y))
	assert.NoError(t, err)
	assert.Len(t, cfg.Pools, 1)
	assert.Equal(t, EndpointInfill, cfg.Pools[0].Endpoint)
	assert.Equal(t, SchemaLlamaCPP, cfg.Pools[0].Schema)
}

func TestLoad_InfillEndpoint_RejectedOnNonLlamaCPPSchemas(t *testing.T) {
	for _, sch := range []string{"openai", "vllm", "anthropic", "google", "ollama"} {
		t.Run(sch, func(t *testing.T) {
			y := fmt.Sprintf(`
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'fim'
    endpoint: 'infill'
    schema: '%s'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
`, sch)
			_, err := Load(writeTempConfig(t, y))
			assert.Error(t, err)
			if err != nil {
				assert.Contains(t, err.Error(), "infill")
				assert.Contains(t, err.Error(), "llamacpp")
			}
		})
	}
}

func TestLoad_InfillEndpoint_RejectsParameters(t *testing.T) {
	y := `
server:
  port: 8080
  api_key: 'x'
pools:
  - model: 'fim'
    endpoint: 'infill'
    schema: 'llamacpp'
    instances: [{ url: 'http://x:1', api_key: 'k' }]
    parameters:
      temperature: 0.2
`
	_, err := Load(writeTempConfig(t, y))
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "chat_completions")
}

func TestRedact(t *testing.T) {
	assert.Equal(t, "", redact(""))
	assert.Equal(t, "****", redact("abc"))
	assert.Equal(t, "***abcd", redact("xyzabcd"))
}
