# To do

## More `/v1/models` fields, in OpenRouter's shape

- `supported_parameters`: the request parameters each pool accepts, based on its backend type. For example, llama.cpp takes `top_k`, `min_p` and `samplers`, vLLM a slightly different set, and Anthropic a much smaller one. Clients can then hide sampling controls that would not work.
- `name` and `description` set in the pool config, so model pickers show friendly names.
- `canonical_slug`: the id the backend really uses, such as `Qwen3.8-27B-Q8_0` behind an alias. The models cache already keeps this id for `/props`.
- `pricing`: zeros by default, configurable for chargeback. OpenRouter clients expect the field.

## Bigger pieces, only if a client needs them

- `POST /v1/responses`, OpenAI's Responses API. vLLM serves it natively. For other backends, aiproxy would have to translate it to chat completions, including Responses items, tool calls and stored-response semantics.
- `GET /api/v1/models/{id}/endpoints` from OpenRouter: list each instance in a pool, with its health and in-flight count.
- `GET /api/v1/generation?id=` from OpenRouter: stats for a past request (latency, tokens, which instance answered). Needs a small buffer of recent requests.
- Model status for llama-server routers: show each model as loaded or unloaded, and optionally pass load and unload requests through.
- Other OpenAI endpoint types: `/v1/audio/transcriptions`, `/v1/audio/speech` and `/v1/images/generations`. Each is a new pool endpoint type.

## Smaller items

- `x-ratelimit-*` response headers. These need the pool `rate_limit` setting to be enforced first: it is parsed but nothing applies it.
- Decide whether the `provider` field should name the instance instead of the backend schema (for example `vllm`). It reports the schema today so that instance URLs are not exposed to clients.
