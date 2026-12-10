# aiproxy

A model-aware, OpenAI-compatible reverse proxy for pools of local/remote LLM backends (llama.cpp, vLLM, OpenAI, Anthropic, Google, Ollama).

> WARNING! This is still a work-in-progress. My main use-case is providing a single OpenAI API-compatible service from which I can reach multiple llama-server (llama.cpp) and vLLM instances in my AI lab. It is working really well for this use-case so far. However I have not yet thoroughly tested the other backend LLM services. If you encounter any problems, please open an issue or PR.

## Backend schemas

| Schema | Description |
| --- | --- |
| `llamacpp` | llama.cpp servers |
| `openai` | OpenAI and OpenAI-compatible providers |
| `vllm` | vLLM servers. `reasoning` becomes `reasoning_content`, and `usage`/`metrics` become a llama.cpp `timings` object. |
| `anthropic` | Anthropic Messages API. Thinking, tool use and prompt caching are mapped to their OpenAI equivalents. |
| `google` | Google Gemini API. Thoughts, function calls and cached tokens are mapped to their OpenAI equivalents. |
| `ollama` | Native Ollama API with NDJSON streaming. Supports `chat_completions` and `embeddings`. For Ollama's `/v1` shim, use `openai`. |

Thinking signatures from Anthropic and Gemini round-trip in `provider_state`.

## Endpoints

| Endpoint | API path |
| --- | --- |
| chat_completions | `/v1/chat/completions` |
| embeddings | `/v1/embeddings` |
| rerank | `/v1/rerank`, `/v1/reranking` |
| infill | `/infill` (llama.cpp only, byte-for-byte pass-through) |
| (model listing) | `GET /v1/models`, `GET /v1/models/{id}` |

Every `/v1` route is also served under `/api/v1` (OpenRouter) and without a prefix (llama-server).

These routes are forwarded unchanged to a pool chosen by `model` (the `model` query parameter for `/props`), or to the only pool that can serve them:

| Route | Schemas | Pools |
| --- | --- | --- |
| `POST /v1/completions` | `openai`, `llamacpp`, `vllm` | `chat_completions` |
| `POST /tokenize`, `/detokenize` | `llamacpp`, `vllm` | any |
| `POST /apply-template` | `llamacpp` | `chat_completions` |
| `GET /props` | `llamacpp` | any |

`GET /health` and `GET /metrics` are served on `server.metrics_port` (default 9090) without an API key.

## Example `config.yaml`

```yaml
server:
  host: '0.0.0.0'
  port: 8080
  metrics_port: 9090  # /health and /metrics; no API key
  api_key: '012345678901234567890123456789'
  tls:
    enabled: false
    # cert_file: '/path/to/server-cert.pem'
    # key_file: '/path/to/server-key.pem'
  # stream_keepalive: 15  # seconds idle before a chat stream gets ": keepalive"; -1 turns it off

log:
  level: 'info'   # debug, info, warn, error
  format: 'json'  # json, console

pools:
  - model: 'qwen3.5-122b'
    endpoint: 'chat_completions'  # chat_completions, embeddings, rerank, infill
    schema: 'llamacpp'            # anthropic, google, openai, llamacpp, ollama, vllm
    instances:
      - url: 'http://192.0.2.11:8080'
        api_key: 'abcdefabcdefabcdefabcdef'
      - url: 'https://192.0.2.12:8080'
        api_key: 'abcdefabcdefabcdefabcdef'
        tls:
          ca_file: '/path/to/backend-ca.pem'  # default: OS CA certs
          insecure_skip_verify: false
    session_timeout: 300       # seconds
    health_check_interval: 30  # seconds
    # inputs: [text, image]
    # context_length: 32768
    # max_completion_tokens: 8192

  - model: 'nemotron-embed-1b-v2'
    endpoint: 'embeddings'
    schema: 'llamacpp'
    instances:
      - url: 'http://192.0.2.13:8080'
        api_key: 'fedcbafedcbafedcbafedcba'
```

See [`config.yaml`](config.yaml) for all options.

## Model details in `/v1/models`

`/v1/models` adds fields from the [OpenRouter models API](https://openrouter.ai/docs/api-reference/list-available-models), filled from each backend. Raw backend data stays under `meta`.

| Field | Meaning |
| --- | --- |
| `context_length`, `top_provider.context_length` | Most tokens per request |
| `top_provider.max_completion_tokens` | Most tokens per reply |
| `architecture.input_modalities` | `text`, `image`, `audio`, `video` |
| `default_parameters` | Sampling defaults (llama.cpp names) |

The pool settings `inputs`, `context_length` and `max_completion_tokens` override what the backend reports. Details are cached for 60 seconds.

## Wire compatibility

- Unknown request and response fields pass through with the `openai`, `llamacpp` and `vllm` schemas. Pool `parameters` win over client values.
- Streams end with a usage chunk unless the client sets `stream_options.include_usage: false`.
- Errors use the OpenAI shape. An error after a stream has started is sent as an OpenRouter-style error chunk with `finish_reason: "error"`.
- Idle chat streams get `: keepalive` comments every `server.stream_keepalive` seconds.
- `X-Request-Id` is taken from the request or generated, and sent to the backend and the client.
- Responses carry the OpenRouter `provider` field, set to the pool schema.
- `models` is the OpenRouter fallback list. The next model is tried when a model is unknown, unhealthy, cannot read the content, or the backend fails or answers 429/5xx.

### Reasoning

The OpenRouter `reasoning` object (`effort`, `max_tokens`, `exclude`, `enabled`) and `reasoning_effort` are mapped to each backend's controls. `effort: "none"` or `enabled: false` turns thinking off, and `exclude: true` removes reasoning from the response.

| Schema | Effort | Off | `max_tokens` |
| --- | --- | --- | --- |
| `llamacpp` | `reasoning_effort` | `reasoning_effort: "none"` | `reasoning_budget_tokens` |
| `vllm` | `reasoning_effort` | `enable_thinking: false` | `thinking_token_budget` |
| `anthropic` | share of `max_tokens` (at least 1024) | no `thinking` block | `thinking.budget_tokens` |
| `google` | `thinkingBudget` (512 to 32768) | `thinkingBudget: 0` | `thinkingBudget` |
| `ollama` | `think: true` | `think: false` | not supported |
| `openai` | forwarded as sent | | |

## Request logging

With `request_log.enabled: true`, every request and response is written to Elasticsearch 9.x or OpenSearch 3.x, one document per exchange in the `aiproxy-requests` data stream. Streamed replies are joined into one response object. See the `request_log` block in [`config.yaml`](config.yaml).

- Logging never blocks a request. Documents are queued in memory and sent in bulk. If the queue is full, entries are dropped and counted.
- Each document holds the request as sent, the response as received, pool overrides, excluded reasoning, the models tried, usage, timings and ECS fields such as `client.ip`. Behind a proxy listed in `server.trusted_proxies`, `client.ip` comes from `X-Forwarded-For`.
- Nothing is truncated. Values that do not fit in `main_document_bytes` (default 1 MiB), such as long text, media and large arrays, move to the `aiproxy-requests-chunks` data stream. `reqlog.Reader.Get` rebuilds the exact request and response from the `event.id`.
- `bodies: metadata` skips bodies, `media: digest` stores only a hash of media, and `routes` selects what is logged.

On connect, `aiproxy` installs the index templates and an ILM (Elasticsearch) or ISM (OpenSearch) policy that rolls over at 30 GB or 7 days and deletes after `retention_days` (default 30). `template.overwrite` and `policy.overwrite` are `never`, `if_newer` (default) or `always`. Custom templates can be set with `template.file`, `template.chunks_file` and `policy.file`; the built-in ones are in [`pkg/reqlog/templates`](pkg/reqlog/templates). New templates apply from the next rollover.

The writer needs to manage index templates and policies and to create and write the data streams. The reader needs `read` on both.

### Cluster guidance

- Keep `bulk.flush_bytes` (default 5 MiB) well under `http.max_content_length` (default 100 MB; 10 MB on small Amazon OpenSearch instances). Keep the document and chunk sizes at a few MiB or less.
- One or two primary shards per data stream is usually enough.
- Bodies are stored in full, so plan disk for all traffic over `retention_days`, or use `bodies: metadata` or `media: digest`.
- For Amazon OpenSearch Service, set `aws.enabled`, `region` and `service` (`es` or `aoss`).

Metrics: `aiproxy_reqlog_entries_total{result}`, `aiproxy_reqlog_documents_total{type,result}`, `aiproxy_reqlog_queue_bytes` and `aiproxy_reqlog_connected`.

## Example `docker-compose.yaml`

```yaml
services:
  aiproxy:
    image: robcowart/aiproxy:latest
    container_name: aiproxy
    restart: unless-stopped
    volumes:
      - ./config.yaml:/etc/aiproxy/config.yaml:ro
    ports:
      - 8080:8080/tcp
      - 9090:9090/tcp
```
