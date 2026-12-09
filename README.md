# aiproxy

A model-aware, OpenAI-compatible reverse proxy for pools of local/remote LLM backends (llama.cpp, vLLM, OpenAI, Anthropic, Google, Ollama).

> WARNING! This is still a work-in-progress. My main use-case is providing a single OpenAI API-compatible service from which I can reach multiple llama-server (llama.cpp) instances in my AI lab. It is working really well for this use-case so far. However I have not yet thoroughly tested the other backend LLM services. If you encounter any problems, please open an issue or PR.

## Supported backend `schema` values

| Schema      | Description                                                                                                                                                                                                                                                |
|-------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `llamacpp`  | llama.cpp servers (OpenAI-compatible wire format, `/health` probe).                                                                                                                                                                                        |
| `openai`    | OpenAI API and OpenAI-compatible providers                                                                                                                                                                                                                 |
| `vllm`      | vLLM servers. Chat responses map `reasoning` to `reasoning_content`, and build a llama.cpp `timings` object from `usage` and `metrics`. Health probe is `/health`.                                                                                        |
| `anthropic` | Anthropic Messages API (`/v1/messages`). Thinking blocks become `reasoning_content`. Tool calls map to `tool_use` and `tool_result` blocks. Signed thinking blocks round-trip in `provider_state`. Cache reads become `cached_tokens`, and cache read plus cache creation are included in `prompt_tokens`. |
| `google`    | Google Gemini API. Thought parts become `reasoning_content`. Function calls map to `functionCall` and `functionResponse`. A turn with function calls finishes as `tool_calls`. Thought signatures round-trip in `provider_state`. `thoughtsTokenCount` and `cachedContentTokenCount` become `reasoning_tokens` and `cached_tokens`. |
| `ollama`    | Native Ollama API (`/api/chat`, `/api/embed`, `/api/tags`) with NDJSON streaming. `thinking` becomes `reasoning_content`. Tool calls round-trip, and a turn that calls a tool finishes as `tool_calls`. Prompt and eval durations become a llama.cpp `timings` object. Supports `chat_completions` and `embeddings`. `rerank` is unsupported. The OpenAI-compatible `/v1/*` shim can use the `openai` schema. |

## Supported Endpoints

| Endpoint         | API path               |
|------------------|------------------------|
| chat_completions | `/v1/chat/completions` |
| embeddings       | `/v1/embeddings`       |
| rerank           | `/v1/rerank`           |
| infill           | `/infill`              |

> `infill` is a byte-for-byte pass-through to llama.cpp's native [`/infill`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-infill-for-code-infilling) endpoint and is only valid with `schema: llamacpp`. Both the request body and the response body (including SSE stream frames) are forwarded unchanged so the wire shape matches llama.cpp exactly. Unlike the other routes there is no `/v1/` alias, no canonical OpenAI envelope, and no `data: [DONE]` sentinel on the stream.

## Example `config.yaml`

```yaml
server:
  host: '0.0.0.0'
  port: 8080
  api_key: '012345678901234567890123456789'

  # TLS/HTTPS Configuration (optional)
  # Uncomment and configure to enable HTTPS
  tls:
    enabled: false  # Set to true to enable HTTPS
    # cert_file: '/path/to/server-cert.pem'     # Server certificate file
    # key_file: '/path/to/server-key.pem'       # Server private key file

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

  - model: 'nemotron-embed-1b-v2'
    endpoint: 'embeddings' # chat_completions, embeddings, rerank, infill (infill requires schema: llamacpp)
    schema: 'llamacpp' # anthropic, google, openai, llamacpp, ollama, vllm
    instances:
      - url: 'http://192.0.2.13:8080'
        api_key: 'fedcbafedcbafedcbafedcba'
    session_timeout: 300       # seconds
    health_check_interval: 30  # seconds
```

`inputs` on a `chat_completions` pool lists what the model accepts: `text`, `image`, `audio`, `video`. `/v1/models` advertises it as `architecture.input_modalities`, so clients can refuse attachments the model cannot read. Without it, the value comes from the backend: llama.cpp sends it in `/v1/models`, and older llama.cpp servers are asked via `/props`. vLLM does not report it, so set `inputs` for vLLM pools.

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
```
