# aiproxy

A model-aware, OpenAI-compatible reverse proxy for pools of local/remote LLM backends (llama.cpp, vLLM, OpenAI, Anthropic, Google, Ollama).

> WARNING! This is still a work-in-progress. My main use-case is providing a single OpenAI API-compatible service from which I can reach multiple llama-server (llama.cpp) and vLLM instances in my AI lab. It is working really well for this use-case so far. However I have not yet thoroughly tested the other backend LLM services. If you encounter any problems, please open an issue or PR.

## Supported backend `schema` values

| Schema | Description |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `llamacpp` | llama.cpp servers (OpenAI-compatible wire format, `/health` probe). |
| `openai` | OpenAI API and OpenAI-compatible providers |
| `vllm` | vLLM servers. Chat responses map `reasoning` to `reasoning_content`, and build a llama.cpp `timings` object from `usage` and `metrics`. Health probe is `/health`. |
| `anthropic` | Anthropic Messages API (`/v1/messages`). Thinking blocks become `reasoning_content`. Tool calls map to `tool_use` and `tool_result` blocks. Signed thinking blocks round-trip in `provider_state`. Cache reads become `cached_tokens`, and cache read plus cache creation are included in `prompt_tokens`. |
| `google` | Google Gemini API. Thought parts become `reasoning_content`. Function calls map to `functionCall` and `functionResponse`. A turn with function calls finishes as `tool_calls`. Thought signatures round-trip in `provider_state`. `thoughtsTokenCount` and `cachedContentTokenCount` become `reasoning_tokens` and `cached_tokens`. |
| `ollama` | Native Ollama API (`/api/chat`, `/api/embed`, `/api/tags`) with NDJSON streaming. `thinking` becomes `reasoning_content`. Tool calls round-trip, and a turn that calls a tool finishes as `tool_calls`. Prompt and eval durations become a llama.cpp `timings` object. Supports `chat_completions` and `embeddings`. `rerank` is unsupported. The OpenAI-compatible `/v1/*` shim can use the `openai` schema. |

## Supported Endpoints

| Endpoint | API path |
| ------------------ | ----------------------------------------- |
| chat_completions | `/v1/chat/completions` |
| embeddings | `/v1/embeddings` |
| rerank | `/v1/rerank`, `/v1/reranking` |
| infill | `/infill` |
| (model listing) | `GET /v1/models`, `GET /v1/models/{id}` |

Every `/v1` route is also served under `/api/v1` (the OpenRouter base URL) and without a prefix (as llama-server does), so a client can point at aiproxy with the base URL it already uses.

These routes are forwarded to the backend unchanged, to pools whose schema serves them. The pool is chosen by the `model` field (the `model` query parameter for `/props`). Without a model, the only pool that can serve the route is used.

| Route | Schemas | Pools | Notes |
| --- | --- | --- | --- |
| `POST /v1/completions`, `/api/v1/completions` | `openai`, `llamacpp`, `vllm` | `chat_completions` | OpenAI legacy completions. Pool `parameters` apply. Streams get keepalives and the error chunk. Unprefixed `/completions` is llama-server's native API and is not served. |
| `POST /tokenize`, `/detokenize` | `llamacpp`, `vllm` | any | The body is the backend's own: llama.cpp reads `content`, vLLM reads `prompt` or `messages`. |
| `POST /apply-template` | `llamacpp` | `chat_completions` | Returns the prompt the chat template builds. |
| `GET /props` | `llamacpp` | any | The `model` query parameter is replaced with the id the backend uses. |

> `infill` is a byte-for-byte pass-through to llama.cpp's native [`/infill`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-infill-for-code-infilling) endpoint and is only valid with `schema: llamacpp`. Both the request body and the response body (including SSE stream frames) are forwarded unchanged so the wire shape matches llama.cpp exactly. Unlike the other routes there is no `/v1/` alias, no canonical OpenAI envelope, and no `data: [DONE]` sentinel on the stream.

## Health and metrics

`GET /health` and `GET /metrics` listen on `server.metrics_port` (default 9090). They use the same host and, when TLS is enabled, the same certificate as the API. They do not require `server.api_key`, and the API port does not serve them.

## Example `config.yaml`

```yaml
server:
  host: '0.0.0.0'
  port: 8080
  metrics_port: 9090  # /health and /metrics; no API key
  api_key: '012345678901234567890123456789'

  # TLS/HTTPS Configuration (optional)
  # Uncomment and configure to enable HTTPS
  tls:
    enabled: false  # Set to true to enable HTTPS
    # cert_file: '/path/to/server-cert.pem'     # Server certificate file
    # key_file: '/path/to/server-key.pem'       # Server private key file

  # stream_keepalive: 15  # seconds idle before a chat stream gets ": keepalive"; -1 turns it off

log:
  level: 'info'   # debug, info, warn, error
  format: 'json'  # json, console

pools:
  - model: 'qwen3.5-122b'
    endpoint: 'chat_completions' # chat_completions, embeddings, rerank, infill (infill requires schema: llamacpp)
    schema: 'llamacpp' # anthropic, google, openai, llamacpp, ollama, vllm
    instances:
      - url: 'http://192.0.2.11:8080'
        api_key: 'abcdefabcdefabcdefabcdef'
        # tls:                                  # May be necessary if URL is https:
        #   ca_file: '/path/to/backend-ca.pem'  # Custom CA certificate for backend validation (use OS-installed CA certs if not specified)
        #   insecure_skip_verify: false         # Set to true to skip certificate verification (not recommended for production)
      - url: 'http://192.0.2.12:8080'
        api_key: 'abcdefabcdefabcdefabcdef'
        tls:
          ca_file: '/path/to/backend-ca.pem'
          insecure_skip_verify: false
    session_timeout: 300       # seconds
    health_check_interval: 30  # seconds
    # inputs: [text, image]    # optional, see below
    # context_length: 32768    # optional, see below
    # max_completion_tokens: 8192

  - model: 'nemotron-embed-1b-v2'
    endpoint: 'embeddings' # chat_completions, embeddings, rerank, infill (infill requires schema: llamacpp)
    schema: 'llamacpp' # anthropic, google, openai, llamacpp, ollama, vllm
    instances:
      - url: 'http://192.0.2.13:8080'
        api_key: 'fedcbafedcbafedcbafedcba'
    session_timeout: 300       # seconds
    health_check_interval: 30  # seconds
```

## Model details in `/v1/models`

Each backend describes its models differently, so `/v1/models` adds normalized fields named after the [OpenRouter models API](https://openrouter.ai/docs/api-reference/list-available-models). The raw backend data stays under `meta`, and vLLM's `max_model_len` is passed through.

| Field | Meaning | Source |
| --- | --- | --- |
| `context_length` | Most tokens one request may use, as the server is configured | llama.cpp `/props` per-slot `n_ctx`, else `meta.n_ctx`; vLLM `max_model_len`; Ollama `num_ctx`, else the trained `context_length`; Gemini `inputTokenLimit` |
| `top_provider.context_length` | Same as `context_length` | |
| `top_provider.max_completion_tokens` | Most tokens one reply may use | Gemini `outputTokenLimit` |
| `architecture.input_modalities` | What the model reads: `text`, `image`, `audio`, `video` | llama.cpp `/v1/models`, else `/props`; Ollama `capabilities` |
| `default_parameters` | Sampling defaults, under llama.cpp names, on `chat_completions` pools | llama.cpp `/props`; Ollama Modelfile parameters; Gemini `temperature`, `topP`, `topK` |

Pool settings replace what the backend reports, and fill in what it does not. `inputs` on a `chat_completions` pool lists what the model accepts, so clients can refuse attachments the model cannot read; vLLM, OpenAI and Anthropic do not report it. `context_length` and `max_completion_tokens` replace the advertised limits. The details are fetched with the listing and cached for 60 seconds.

## Wire compatibility

aiproxy speaks the OpenAI API and keeps what it does not model, so llama.cpp and OpenRouter clients work unchanged.

- Unknown fields pass through. With the `openai`, `llamacpp` and `vllm` schemas, request fields aiproxy does not model (for example `top_k`, `min_p`, `samplers`, `dry_*`, `cache_prompt`, `logit_bias`, `transforms`) reach the backend, and unknown response fields (for example `prompt_progress`, `usage.cost`) reach the client. This applies at every level, including messages and choices. Pool `parameters` still win over client values. The `anthropic`, `google` and `ollama` schemas build native requests from the modeled fields only.
- Streams always ask the backend for usage, and end with a usage chunk unless the client sets `stream_options.include_usage: false`. `prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens` are kept as the backend reports them.
- Errors use the OpenAI shape `{"error":{"message","type","param","code"}}`. Backend errors keep their status and are rewritten into this shape (llama.cpp, vLLM, FastAPI `detail` and plain-text bodies are recognized). An error after a stream has started ends the stream with an OpenRouter-style chunk that has an `error` object and `finish_reason: "error"`, and no `[DONE]`.
- A chat stream that is idle for `server.stream_keepalive` seconds gets an SSE comment (`: keepalive`). If the backend has not answered by then, the stream starts with status 200 and a later backend error is sent as the error chunk above.
- `X-Request-Id` is taken from the request, or generated, and returned on the response. It is sent to the backend and logged on both access-log lines.
- Chat responses and chunks carry the OpenRouter `provider` field, set to the pool schema (for example `vllm`) unless the backend sent one. Use `X-Request-Id` and the access log to see which instance answered.
- `models` is the OpenRouter fallback list. `model` is tried first, then each entry of `models`. The next model is tried when a model is unknown or serves another endpoint, when no instance is healthy, when the content has a part the model cannot read, or when the backend fails to connect or answers 429 or 5xx. The last model's error is returned. `models` is not sent to the backend.
- `return_progress: true` reaches llama.cpp like any other field, and its `prompt_progress` stream events reach the client.

### Reasoning

The OpenRouter `reasoning` object (`effort`, `max_tokens`, `exclude`, `enabled`) is mapped to each backend's own controls. `reasoning_effort` also works and wins over `reasoning.effort`. `effort: "none"` or `enabled: false` turns thinking off. `exclude: true` removes reasoning from the response for every schema.

| Schema | Effort | Off | `max_tokens` |
| --- | --- | --- | --- |
| `llamacpp` | `reasoning_effort` | `reasoning_effort: "none"` | `reasoning_budget_tokens` |
| `vllm` | `reasoning_effort` | `chat_template_kwargs` `enable_thinking: false` and `thinking: false` | `thinking_token_budget` |
| `anthropic` | `thinking.budget_tokens` is that share of `max_tokens` (xhigh 0.95, high 0.8, medium 0.5, low 0.2, minimal 0.1), at least 1024 | no `thinking` block | `thinking.budget_tokens` |
| `google` | `thinkingConfig.thinkingBudget` (minimal 512, low 1024, medium 8192, high 24576, xhigh 32768, else dynamic) | `thinkingBudget: 0` | `thinkingBudget` |
| `ollama` | `think: true` | `think: false` | not supported |
| `openai` | `reasoning` is forwarded as sent | | |

With Anthropic, `max_tokens` is raised above the budget when needed, and `temperature` and `top_p` are dropped, because extended thinking rejects them. Gemini returns thoughts only when reasoning was asked for and not excluded.

## Request logging

With `request_log.enabled: true`, aiproxy writes every request and response to Elasticsearch 9.x or OpenSearch 3.x. Each exchange is one document in the `aiproxy-requests` data stream. A streamed reply is joined back into one response object, the same shape as a non-streamed reply. Nothing is truncated: values too large for one document move to the `aiproxy-requests-chunks` data stream, and aiproxy can rebuild the exact request and response from the event id. See the `request_log` block in [`config.yaml`](config.yaml) for all options.

Logging never slows down or fails a request. Entries wait in a memory queue of `queue_bytes` (default 256 MiB) and are sent with the bulk API every `bulk.flush_interval` seconds, or sooner when `bulk.flush_bytes` is reached. If the cluster is down at startup, aiproxy serves requests and connects in the background. When the queue is full, new entries are dropped and counted in `aiproxy_reqlog_entries_total{result="dropped"}`. On shutdown, aiproxy waits up to the shutdown timeout for the queue to empty.

### What is logged

- The request as the client sent it, under `request`. Pool `parameters` that aiproxy applied are under `aiproxy.overrides`.
- The response as the client received it, under `response`. Reasoning removed by `reasoning.exclude: true` is put back as `reasoning_content` in the logged response, and `aiproxy.reasoning_excluded` is set to `true`.
- ECS fields: `@timestamp`, `event.id` (a UUIDv7), `event.duration`, `event.outcome`, `client.ip` and `client.port`, `source.ip`, `url.path`, `http.request.method`, `http.response.status_code`, `user_agent.original`.
- aiproxy fields: `aiproxy.request_id` (the `X-Request-Id`), `route`, `model`, `pool`, `schema`, `instance`, `stream`, `usage`, `time_to_first_token`, and `attempts`, one per model tried from `models`.

A body that is not JSON is stored as a string in `aiproxy.request_body` or `aiproxy.response_body`, or as base64 in `aiproxy.request_body_base64` or `aiproxy.response_body_base64` when it is not UTF-8. `bodies: metadata` logs everything except the bodies. `routes` selects what is logged: `chat_completions`, `completions`, `embeddings`, `rerank`, `infill`, `tokenize`, `detokenize`, `apply_template`, `props`, `models` and `other`. `/health` and `/metrics` are never logged.

`client.ip` is the TCP peer, unless the peer is in `server.trusted_proxies`. Then aiproxy reads `X-Forwarded-For` from the right, skips trusted addresses, and uses the first untrusted one. `source.ip` is always the TCP peer.

### Large documents and chunks

A main document is kept under `main_document_bytes` (default 1 MiB). The rest is moved to chunk documents, and the main document records each move in `aiproxy.manifest`:

- Message `content` arrays are joined into one text string, so search and highlighting see the text. The parts are kept, and the array is rebuilt exactly.
- Base64 media (image, audio and video data URLs, `input_audio`) moves to raw chunks of `raw_chunk_bytes` (default 1 MiB) and is replaced by `aiproxy-chunk://<event.id>/<path>`. `media: digest` stores only the MIME type, size and sha256.
- Long strings keep a 4 KiB preview in the main document. The rest goes to text chunks of `text_chunk_bytes` (default 256 KiB). Each chunk has a `text` field for search and 256 bytes of `context_before`, so a phrase across a cut can still be found.
- Large arrays or objects, such as a big `messages` list or embeddings, move to raw chunks as JSON.

If a document is rejected for a mapping error, aiproxy sends it again with `request` and `response` stored as strings in `aiproxy.request_json` and `aiproxy.response_json`. Nothing is lost.

`reqlog.Reader.Get` takes an `event.id` and returns the rebuilt request and response. It reports missing and omitted values instead of failing. `Reader.OpenValue` streams one moved value, such as an image, and checks its sha256. A chunk document has `event.id`, `chunk.path`, `chunk.seq` and `chunk.count`, so `event.id:<id>` in Kibana or OpenSearch Dashboards finds every document of one exchange.

### Templates and lifecycle

On connect, aiproxy installs an index template for each data stream and, unless `policy.enabled: false`, an ILM policy (Elasticsearch) or ISM policy (OpenSearch). The policy rolls over at 30 GB per primary shard or 7 days, and deletes indices `retention_days` (default 30) after rollover. `template.overwrite` and `policy.overwrite` control what happens when one already exists:

| Value | Effect |
| --- | --- |
| `never` | Keep the existing one |
| `if_newer` | Replace it only when it is older than aiproxy's built-in version (default) |
| `always` | Replace it on every connect |

`template.file`, `template.chunks_file` and `policy.file` replace the built-in templates. They are Go templates and can use `{{.Index}}`, `{{.ChunksIndex}}`, `{{.Policy}}`, `{{.RetentionDays}}` and `{{.Version}}`. The built-in templates are in [`pkg/reqlog/templates`](pkg/reqlog/templates). The mappings cover the OpenAI, OpenRouter, llama.cpp and vLLM request and response fields. Objects with arbitrary keys, such as tool `parameters`, `response_format` and `chat_template_kwargs`, are `flattened` on Elasticsearch and `flat_object` on OpenSearch. `tool_choice`, `function_call`, `logit_bias`, `guided_json`, `logits_processors` and the `/tokenize` response `tokens` can be a scalar or an object, so an object is stored as a JSON string, and the rebuild restores it. A stream that is not OpenAI or llama.cpp is kept as `response.frames`, the data of each SSE event as sent. Large arrays such as `logprobs` and token ids are stored but not indexed. The mappings are `dynamic: false`, so other fields do not add mapped fields. They are still stored in `_source` and returned. The index names do not match `logs-*-*`, so the built-in `logs` template, and its synthetic `_source`, do not apply.

The writer needs to manage index templates and policies, create and auto-create the data streams, and write documents. The reader needs only `read` on both data streams.

### Cluster guidance

- The default sizes are safe for a default cluster. `http.max_content_length` defaults to 100 MB, and a bulk request is about `flush_bytes` (5 MiB). Keep `flush_bytes` well under that limit, and keep `main_document_bytes`, `text_chunk_bytes` and `raw_chunk_bytes` at a few MiB or less. Documents over a few MiB use much heap during indexing and slow down search and highlighting.
- The templates set `index.codec: best_compression`, a 10s `refresh_interval`, and `index.highlight.max_analyzed_offset: 2000000`, so highlighting works on full text chunks.
- Most of the volume is chunks. One or two primary shards per data stream is usually enough. Add replicas to suit your cluster.
- `_source` holds the bodies, so plan disk for the full traffic until `retention_days`. Use `bodies: metadata` or `media: digest` to log much less.
- On Amazon OpenSearch Service, set `aws.enabled: true` with `region` and `service` (`es` or `aoss`). Credentials come from the default AWS chain. The bulk request size limit there depends on the instance type (10 MB on the smallest), so keep `flush_bytes` under it.

### Metrics

| Metric | Meaning |
| --- | --- |
| `aiproxy_reqlog_entries_total{result}` | Entries `queued`, `indexed`, `dropped` or `failed` |
| `aiproxy_reqlog_documents_total{type,result}` | Main and chunk documents `indexed` or `failed` |
| `aiproxy_reqlog_queue_bytes` | Bytes waiting to be written |
| `aiproxy_reqlog_connected` | 1 when the cluster is reachable and the templates are installed |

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
