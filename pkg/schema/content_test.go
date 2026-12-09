package schema

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	pngPart   = `{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBOR"}}`
	urlPart   = `{"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}`
	audioPart = `{"type":"input_audio","input_audio":{"data":"UklGR","format":"wav"}}`
	videoPart = `{"type":"input_video","input_video":{"data":"AAAAG","format":"mp4"}}`
)

func userParts(parts ...string) *ChatRequest {
	content := "[" + `{"type":"text","text":"look"}`
	for _, p := range parts {
		content += "," + p
	}
	content += "]"
	return &ChatRequest{Model: "m", Messages: []Message{{Role: "user", Content: json.RawMessage(content)}}}
}

func TestMessageContentParts(t *testing.T) {
	parts, err := messageContentParts(json.RawMessage(`"hi"`))
	require.NoError(t, err)
	assert.Equal(t, []contentPart{{Text: "hi"}}, parts)

	parts, err = messageContentParts(json.RawMessage(`[{"type":"text","text":"a"},` + pngPart + `,` + urlPart + `,` + audioPart + `,` + videoPart + `,{"type":"other"}]`))
	require.NoError(t, err)
	require.Len(t, parts, 5)
	assert.Equal(t, "a", parts[0].Text)
	assert.Equal(t, &mediaPart{Kind: "image", MimeType: "image/png", Data: "iVBOR"}, parts[1].Media)
	assert.Equal(t, &mediaPart{Kind: "image", URL: "https://example.com/cat.jpg"}, parts[2].Media)
	assert.Equal(t, &mediaPart{Kind: "audio", MimeType: "audio/wav", Data: "UklGR"}, parts[3].Media)
	assert.Equal(t, &mediaPart{Kind: "video", MimeType: "video/mp4", Data: "AAAAG"}, parts[4].Media)

	_, err = messageContentParts(json.RawMessage(`[{"type":"image_url","image_url":{"url":"ftp://x"}}]`))
	assert.Error(t, err)
}

func TestParseDataURL(t *testing.T) {
	mime, data, ok := parseDataURL("data:image/jpeg;base64,abc")
	assert.True(t, ok)
	assert.Equal(t, "image/jpeg", mime)
	assert.Equal(t, "abc", data)
	_, _, ok = parseDataURL("data:text/plain,hello")
	assert.False(t, ok)
	_, _, ok = parseDataURL("abc")
	assert.False(t, ok)
}

func TestAnthropicTranslator_UserImages(t *testing.T) {
	br, err := (&AnthropicTranslator{}).ChatBackendRequest(userParts(pngPart, urlPart))
	require.NoError(t, err)
	var body struct {
		Messages []anthropicMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(br.Body, &body))
	assert.Equal(t, []anthropicPart{
		{Type: "text", Text: "look"},
		{Type: "image", Source: &anthropicSource{Type: "base64", MediaType: "image/png", Data: "iVBOR"}},
		{Type: "image", Source: &anthropicSource{Type: "url", URL: "https://example.com/cat.jpg"}},
	}, body.Messages[0].Content)
}

func TestAnthropicTranslator_RejectsAudioVideo(t *testing.T) {
	for _, p := range []string{audioPart, videoPart, `{"type":"image_url","image_url":{"url":"data:image/bmp;base64,Qk0"}}`} {
		_, err := (&AnthropicTranslator{}).ChatBackendRequest(userParts(p))
		assert.True(t, errors.Is(err, ErrUnsupportedContent), p)
	}
}

func TestGoogleTranslator_UserMedia(t *testing.T) {
	br, err := (&GoogleTranslator{}).ChatBackendRequest(userParts(pngPart, audioPart, videoPart))
	require.NoError(t, err)
	var body struct {
		Contents []geminiContent `json:"contents"`
	}
	require.NoError(t, json.Unmarshal(br.Body, &body))
	assert.Equal(t, []geminiPart{
		{Text: "look"},
		{InlineData: &geminiBlob{MimeType: "image/png", Data: "iVBOR"}},
		{InlineData: &geminiBlob{MimeType: "audio/wav", Data: "UklGR"}},
		{InlineData: &geminiBlob{MimeType: "video/mp4", Data: "AAAAG"}},
	}, body.Contents[0].Parts)
}

func TestGoogleTranslator_RejectsImageURL(t *testing.T) {
	_, err := (&GoogleTranslator{}).ChatBackendRequest(userParts(urlPart))
	assert.True(t, errors.Is(err, ErrUnsupportedContent))
}

func TestOllamaTranslator_UserImages(t *testing.T) {
	br, err := (&OllamaTranslator{}).ChatBackendRequest(userParts(pngPart))
	require.NoError(t, err)
	var body struct {
		Messages []ollamaMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(br.Body, &body))
	assert.Equal(t, "look", body.Messages[0].Content)
	assert.Equal(t, []string{"iVBOR"}, body.Messages[0].Images)
}

func TestOllamaTranslator_RejectsUnsupportedMedia(t *testing.T) {
	for _, p := range []string{urlPart, audioPart, videoPart} {
		_, err := (&OllamaTranslator{}).ChatBackendRequest(userParts(p))
		assert.True(t, errors.Is(err, ErrUnsupportedContent), p)
	}
}

func TestOpenAICompatible_PassesPartsThrough(t *testing.T) {
	req := userParts(pngPart, audioPart, videoPart)
	for _, tr := range []Translator{&OpenAITranslator{}, &LlamaCPPTranslator{}, &VLLMTranslator{}} {
		br, err := tr.ChatBackendRequest(req)
		require.NoError(t, err, tr.Name())
		var body struct {
			Messages []Message `json:"messages"`
		}
		require.NoError(t, json.Unmarshal(br.Body, &body))
		assert.JSONEq(t, string(req.Messages[0].Content), string(body.Messages[0].Content), tr.Name())
	}
}
