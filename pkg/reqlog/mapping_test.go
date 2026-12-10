package reqlog

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mappedFields returns the leaf paths of a rendered template. Leaves that index any content below them (flattened
// and flat_object) are also returned with a trailing ".".
func mappedFields(t *testing.T, tmpl []byte) map[string]string {
	t.Helper()
	var v struct {
		Template struct {
			Mappings struct {
				Properties map[string]json.RawMessage `json:"properties"`
			} `json:"mappings"`
		} `json:"template"`
	}
	require.NoError(t, json.Unmarshal(tmpl, &v))
	out := map[string]string{}
	var walk func(props map[string]json.RawMessage, prefix string)
	walk = func(props map[string]json.RawMessage, prefix string) {
		for k, raw := range props {
			var f struct {
				Type       string                     `json:"type"`
				Enabled    *bool                      `json:"enabled"`
				Properties map[string]json.RawMessage `json:"properties"`
			}
			require.NoError(t, json.Unmarshal(raw, &f))
			p := prefix + k
			assert.Nil(t, f.Enabled, "%s: a disabled object has no type, so Dashboards and Kibana show it as unmapped", p)
			switch {
			case f.Properties != nil:
				walk(f.Properties, p+".")
			case f.Type == "flattened" || f.Type == "flat_object":
				out[p+"."] = f.Type
				out[p] = f.Type
			default:
				out[p] = f.Type
			}
		}
	}
	walk(v.Template.Mappings.Properties, "")
	return out
}

// unmapped returns the leaf paths of doc that the mapping does not cover.
func unmapped(doc any, mapped map[string]string) []string {
	var out []string
	var walk func(v any, p string)
	walk = func(v any, p string) {
		for i := len(p); i > 0; i-- {
			if p[i-1] == '.' {
				if _, ok := mapped[p[:i]]; ok {
					return
				}
			}
		}
		switch x := v.(type) {
		case map[string]any:
			if _, ok := mapped[p]; ok && len(x) == 0 {
				return
			}
			for k, c := range x {
				walk(c, strings.TrimPrefix(p+"."+k, "."))
			}
		case []any:
			for _, c := range x {
				walk(c, p)
			}
		default:
			if _, ok := mapped[p]; !ok {
				out = append(out, p)
			}
		}
	}
	walk(doc, "")
	return out
}

// mappingCorpus is a set of requests and responses with every field the templates should cover.
var mappingCorpus = []struct {
	route, req, resp, mime string
}{
	{"chat_completions", `{
		"model":"qwen","models":["a","b"],"stream":true,"stream_options":{"include_usage":true,"include_obfuscation":false},
		"messages":[
			{"role":"system","content":"be brief","name":"sys"},
			{"role":"user","content":[{"type":"text","text":"look","cache_control":{"type":"ephemeral"}},{"type":"image_url","image_url":{"url":"https://x/y.png","detail":"high"}},{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"input_video","input_video":{"data":"AAAA","format":"mp4"}},{"type":"video_url","video_url":{"url":"https://x/v.mp4"}},{"type":"file","file":{"filename":"a.pdf","file_data":"data:application/pdf;base64,JVBE","file_id":"f1"}}]},
			{"role":"assistant","content":null,"reasoning_content":"r","reasoning":"r","reasoning_details":[{"type":"reasoning.text","text":"r"}],"refusal":"no","tool_calls":[{"id":"c1","type":"function","index":0,"function":{"name":"f","arguments":"{}"}}],"provider_state":{"anthropic":{"signature":"s"}},"annotations":[{"type":"url_citation"}],"audio":{"id":"a1"},"prefix":true},
			{"role":"tool","tool_call_id":"c1","content":"42"}
		],
		"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"top_a":0.1,"typical_p":1,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1.1,"repeat_penalty":1.1,"repeat_last_n":64,"length_penalty":1,
		"n":1,"best_of":1,"echo":false,"stop":["\n"],"max_tokens":10,"max_completion_tokens":10,"min_tokens":1,"n_predict":10,"seed":12345678901,
		"logprobs":true,"top_logprobs":2,"n_probs":2,"logit_bias":{"15043":-100},"user":"u","session_id":"s",
		"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string","enum":["x"]}},"required":["a"]},"strict":true}}],
		"tool_choice":{"type":"function","function":{"name":"f"}},"parallel_tool_calls":true,"functions":[{"name":"g","parameters":{}}],"function_call":"auto",
		"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object"}}},"json_schema":{"type":"object"},"grammar":"root ::= x",
		"guided_json":{"type":"object"},"guided_regex":"a+","guided_choice":["a","b"],"guided_grammar":"g","guided_decoding_backend":"xgrammar","structured_outputs":{"json":{}},
		"reasoning":{"effort":"high","max_tokens":100,"exclude":false,"enabled":true},"reasoning_effort":"high","reasoning_format":"auto","include_reasoning":true,"reasoning_budget_tokens":100,"thinking_token_budget":100,
		"chat_template":"{{x}}","chat_template_kwargs":{"enable_thinking":false},"add_generation_prompt":true,"continue_final_message":false,
		"provider":{"order":["x"],"allow_fallbacks":false},"route":"fallback","transforms":["middle-out"],"plugins":[{"id":"web"}],"usage":{"include":true},"metadata":{"k":"v"},"prediction":{"type":"content","content":"x"},
		"modalities":["text"],"audio":{"voice":"x"},"web_search_options":{"search_context_size":"low"},"service_tier":"auto","store":false,"verbosity":"low","prompt_cache_key":"k","safety_identifier":"s",
		"cache_prompt":true,"id_slot":0,"n_keep":0,"n_indent":0,"n_cmpl":1,"min_keep":0,"ignore_eos":false,"samplers":["top_k","min_p"],"dynatemp_range":0,"dynatemp_exponent":1,"mirostat":0,"mirostat_tau":5,"mirostat_eta":0.1,
		"dry_multiplier":0,"dry_base":1.75,"dry_allowed_length":2,"dry_penalty_last_n":-1,"dry_sequence_breakers":["\n"],"xtc_probability":0,"xtc_threshold":0.1,"t_max_predict_ms":0,"t_max_prompt_ms":0,
		"return_tokens":false,"return_progress":true,"timings_per_token":false,"post_sampling_probs":false,"parse_tool_calls":true,"thinking_forced_open":false,"lora":[{"id":0,"scale":1}],
		"use_beam_search":false,"stop_token_ids":[2],"include_stop_str_in_output":false,"skip_special_tokens":true,"spaces_between_special_tokens":true,"add_special_tokens":false,"truncate_prompt_tokens":10,"prompt_logprobs":1,
		"allowed_token_ids":[1,2],"bad_words":["x"],"logits_processors":[{"qualname":"x"}],"mm_processor_kwargs":{"fps":1},"priority":0,"request_id":"r","return_tokens_as_token_ids":false,"cache_salt":"s","kv_transfer_params":{"a":1},"vllm_xargs":{"a":1}
	}`, "", "text/event-stream"},
	{"chat_completions", `{"model":"qwen","messages":[{"role":"user","content":"hi"}],"tool_choice":"auto","logit_bias":[[15043,1.0]]}`, `{
		"id":"c1","object":"chat.completion","created":1,"model":"qwen","provider":"llamacpp","system_fingerprint":"fp","service_tier":"default",
		"choices":[{"index":0,"finish_reason":"tool_calls","native_finish_reason":"tool_use","stop_reason":2,"token_ids":[1,2],
			"message":{"role":"assistant","content":"x","reasoning_content":"r","reasoning":"r","reasoning_details":[{"type":"reasoning.encrypted","data":"e"}],"refusal":null,
				"tool_calls":[{"id":"c1","type":"function","index":0,"function":{"name":"f","arguments":"{\"a\":1}"}}],"provider_state":{"google":{"thought_signature":"x"}},"annotations":[{"type":"url_citation","url_citation":{"url":"u"}}],"audio":{"id":"a"}},
			"logprobs":{"content":[{"token":"x","logprob":-1,"bytes":[120],"top_logprobs":[{"token":"x","logprob":-1}]}]}}],
		"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":0,"cache_write_tokens":0,"audio_tokens":0},
			"completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":0,"image_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"cost":0.001,"is_byok":false,"cost_details":{"upstream_inference_cost":0},"server_tool_use":{"web_search_requests":1}},
		"timings":{"cache_n":1,"prompt_n":1,"prompt_ms":1.5,"prompt_per_token_ms":1.5,"prompt_per_second":600,"predicted_n":1,"predicted_ms":1,"predicted_per_token_ms":1,"predicted_per_second":1000,"draft_n":0,"draft_n_accepted":0},
		"prompt_text":null,"prompt_token_ids":[1,2],"prompt_logprobs":[null,{"1":{"logprob":-1}}],"kv_transfer_params":{"a":1}
	}`, "application/json"},
	{"chat_completions", `{"model":"qwen","messages":[{"role":"user","content":"hi"}]}`, `{"error":{"message":"bad","type":"invalid_request_error","code":400,"param":"model","metadata":{"raw":"x"}}}`, "application/json"},
	{"completions", `{"model":"qwen","prompt":["a",[1,2]],"suffix":"z","echo":true,"best_of":2,"logprobs":1}`,
		`{"id":"c","object":"text_completion","created":1,"model":"qwen","choices":[{"index":0,"text":"b","finish_reason":"length","logprobs":{"tokens":["b"],"token_logprobs":[-1],"top_logprobs":[{"b":-1}],"text_offset":[0]}}]}`, "application/json"},
	{"embeddings", `{"model":"e","input":["a","b"],"encoding_format":"float","dimensions":2,"embd_normalize":2,"user":"u"}`,
		`{"object":"list","model":"e","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]},{"object":"embedding","index":1,"embedding":"AAAA"}],"usage":{"prompt_tokens":2,"total_tokens":2}}`, "application/json"},
	{"rerank", `{"model":"r","query":"q","documents":["a","b"],"top_n":1,"return_documents":true,"return_text":true}`,
		`{"object":"list","model":"r","results":[{"index":0,"relevance_score":0.9,"document":{"text":"a"}}],"usage":{"prompt_tokens":2,"total_tokens":2}}`, "application/json"},
	{"infill", `{"input_prefix":"a","input_suffix":"b","input_extra":[{"filename":"f.go","text":"x"}],"prompt":"p","n_predict":5}`,
		`{"index":0,"content":"x","tokens":[1],"id_slot":0,"stop":true,"model":"m","tokens_predicted":1,"tokens_evaluated":2,"tokens_cached":0,"truncated":false,"has_new_line":false,"stop_type":"eos","stopping_word":"","prompt":"p",
		"generation_settings":{"n_predict":5,"samplers":["top_k"]},"timings":{"prompt_n":1,"prompt_ms":1},"completion_probabilities":[{"id":1,"token":"x","logprob":-1,"bytes":[120],"top_logprobs":[{"id":1,"token":"x","logprob":-1,"bytes":[120]}]},{"id":2,"token":"y","prob":0.5,"bytes":[121],"top_probs":[{"id":2,"token":"y","prob":0.5,"bytes":[121]}]}]}`, "application/json"},
	{"tokenize", `{"content":"hi","add_special":true,"parse_special":true,"with_pieces":true}`, `{"tokens":[{"id":1,"piece":"hi"}]}`, "application/json"},
	{"detokenize", `{"tokens":[1,2]}`, `{"content":"hi"}`, "application/json"},
	{"apply_template", `{"messages":[{"role":"user","content":"hi"}]}`, `{"prompt":"<|user|>hi"}`, "application/json"},
	{"props", ``, `{"default_generation_settings":{"n_ctx":4096,"params":{"top_k":40}},"total_slots":4,"model_path":"/m.gguf","model_alias":"m","chat_template":"{{x}}","chat_template_caps":{"supports_tools":true},
		"modalities":{"vision":true,"audio":false},"build_info":"b1","bos_token":"<s>","eos_token":"</s>","is_sleeping":false,"webui":true}`, "application/json"},
	{"models", ``, `{"object":"list","data":[{"id":"m","object":"model","created":1,"owned_by":"llamacpp","aliases":["x"],"context_length":4096,"max_model_len":4096,"architecture":{"input_modalities":["text"]},"top_provider":{"context_length":4096},"default_parameters":{"temperature":0.7},"meta":{"n_ctx_train":4096}}]}`, "application/json"},
}

var mappingStream = sse(
	`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen","system_fingerprint":"fp","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"r","content":"Hi"}}]}`,
	`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"t","type":"function","function":{"name":"f","arguments":"{}"}}]},"logprobs":{"content":[{"token":"x","logprob":-1}]}}]}`,
	`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"prompt_tokens_details":{"cached_tokens":0}},"timings":{"cache_n":0,"prompt_n":1,"prompt_ms":1,"prompt_per_token_ms":1,"prompt_per_second":1,"predicted_n":1,"predicted_ms":1,"predicted_per_token_ms":1,"predicted_per_second":1,"draft_n":0,"draft_n_accepted":0}}`,
	`[DONE]`,
)

func mappingEntries() []*Entry {
	start := time.Date(2026, 12, 10, 9, 0, 0, 0, time.UTC)
	base := func(route string) *Entry {
		return &Entry{
			EventID: NewEventID(start), Start: start, End: start.Add(time.Second), FirstByte: start.Add(time.Millisecond),
			RequestID: "r", SessionID: "s", Method: http.MethodPost, Path: "/v1/x", Query: "a=b", UserAgent: "ua",
			ClientIP: "192.0.2.1", ClientPort: 1, SourceIP: "192.0.2.2", SourcePort: 2,
			Route: route, Model: "m", Pool: "m", Schema: "llamacpp", Instance: "http://i", Status: 200, RequestBytes: 1, ResponseBytes: 1,
			Attempts:  []Attempt{{Model: "m", Pool: "m", Instance: "http://i", Status: 503, Error: "unavailable"}},
			Overrides: map[string]any{"temperature": 0.2, "chat_template_kwargs": map[string]any{"enable_thinking": false}},
			Bodies:    true,
		}
	}
	var out []*Entry
	for _, c := range mappingCorpus {
		e := base(c.route)
		e.RequestBody = []byte(c.req)
		e.ResponseType = c.mime
		e.ResponseBody = []byte(c.resp)
		if c.mime == "text/event-stream" {
			e.Stream = true
			e.ResponseBody = mappingStream
			e.ExcludedReasoning = map[int]string{0: "hidden"}
		}
		out = append(out, e)
	}

	big := base("chat_completions")
	img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte(strings.Repeat("px", 40000)))
	msgs := []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": words(200 << 10)}, map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}}}}}
	for i := 0; i < 400; i++ {
		msgs = append(msgs, map[string]any{"role": "user", "content": words(300)})
	}
	big.RequestBody, _ = json.Marshal(map[string]any{"model": "m", "messages": msgs})
	big.ResponseType = "application/json"
	big.ResponseBody = []byte(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"` + words(100<<10) + `"}}]}`)
	out = append(out, big)

	frames := base("other")
	frames.Stream = true
	frames.ResponseType = "text/event-stream"
	frames.ResponseBody = sse(`{"type":"message_start","message":{"id":"m","usage":{"input_tokens":1}}}`, `not json`)
	out = append(out, frames)

	text := base("other")
	text.RequestBody = []byte("not json")
	text.ResponseBody = []byte{0xff, 0xfe}
	out = append(out, text)

	meta := base("chat_completions")
	meta.Bodies = false
	out = append(out, meta)
	return out
}

func TestTemplatesCoverDocuments(t *testing.T) {
	for _, es := range []bool{true, false} {
		t.Run(fmt.Sprintf("elasticsearch=%v", es), func(t *testing.T) {
			data := templateData{Index: "aiproxy-requests", ChunksIndex: "aiproxy-requests-chunks", Policy: "p", Elasticsearch: es, RetentionDays: 30, Version: templateVersion}
			mainTmpl, err := renderTemplate("requests.json", "", data)
			require.NoError(t, err)
			chunkTmpl, err := renderTemplate("chunks.json", "", data)
			require.NoError(t, err)
			mainMap, chunkMap := mappedFields(t, mainTmpl), mappedFields(t, chunkTmpl)
			assert.Less(t, len(mainMap), 1500)

			missing := map[string]bool{}
			for _, e := range mappingEntries() {
				for _, safe := range []bool{false, true} {
					res, err := split(buildDocument(e), testLimits, MediaKeep, safe)
					require.NoError(t, err)
					var main map[string]any
					require.NoError(t, json.Unmarshal(res.Main.Body, &main))
					for _, p := range unmapped(main, mainMap) {
						missing["main: "+p] = true
					}
					for _, c := range res.Chunks {
						var cd map[string]any
						require.NoError(t, json.Unmarshal(c.Body, &cd))
						for _, p := range unmapped(cd, chunkMap) {
							missing["chunk: "+p] = true
						}
					}
				}
			}
			var list []string
			for p := range missing {
				list = append(list, p)
			}
			sort.Strings(list)
			assert.Empty(t, list)
		})
	}
}

func TestMixedFieldsRoundTrip(t *testing.T) {
	req := `{"model":"m","tool_choice":{"type":"function","function":{"name":"f"}},"logit_bias":[[1,2.5]],"function_call":"auto","messages":[{"role":"user","content":"hi"}]}`
	res, rec := roundTrip(t, testDoc(t, req, ""), MediaKeep, false, false, nil)
	assert.True(t, rec.Complete, rec.Missing)
	assert.JSONEq(t, req, string(rec.Request))
	var main map[string]any
	require.NoError(t, json.Unmarshal(res.Main.Body, &main))
	r := main["request"].(map[string]any)
	assert.JSONEq(t, `{"type":"function","function":{"name":"f"}}`, r["tool_choice"].(string))
	assert.Equal(t, `[[1,2.5]]`, r["logit_bias"])
	assert.Equal(t, "auto", r["function_call"])

	_, rec = roundTrip(t, testDoc(t, req, ""), MediaKeep, true, false, nil)
	assert.JSONEq(t, req, string(rec.Request))
}
