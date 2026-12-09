package schema

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExtraRoundTrip(t *testing.T) {
	in := `{"model":"m","top_k":40,"dry_multiplier":0.8,"messages":[{"role":"user","content":"hi","cache_control":{"type":"ephemeral"}}]}`
	var req ChatRequest
	require.NoError(t, json.Unmarshal([]byte(in), &req))
	assert.Equal(t, "m", req.Model)
	assert.Equal(t, Extra{"top_k": json.RawMessage("40"), "dry_multiplier": json.RawMessage("0.8")}, req.Extra)
	assert.Equal(t, json.RawMessage(`{"type":"ephemeral"}`), req.Messages[0].Extra["cache_control"])

	out, err := json.Marshal(req)
	require.NoError(t, err)
	assert.JSONEq(t, in, string(out))
}

func TestExtraDoesNotOverrideModeledFields(t *testing.T) {
	req := ChatRequest{Model: "m", Extra: Extra{"model": json.RawMessage(`"x"`), "stream": json.RawMessage("true")}}
	out, err := json.Marshal(req)
	require.NoError(t, err)
	assert.JSONEq(t, `{"model":"m","messages":null}`, string(out))
}

func TestOpenAIBackendRequestKeepsExtra(t *testing.T) {
	var req ChatRequest
	require.NoError(t, json.Unmarshal([]byte(`{"model":"m","messages":[],"samplers":["min_p"]}`), &req))
	br, err := (&LlamaCPPTranslator{}).ChatBackendRequest(&req)
	require.NoError(t, err)
	assert.Contains(t, string(br.Body), `"samplers":["min_p"]`)
}
