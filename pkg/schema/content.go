package schema

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// ErrUnsupportedContent is returned when a message holds a content part the backend provider cannot accept, such as
// audio sent to Anthropic. The frontend answers it with 400 rather than 500.
var ErrUnsupportedContent = errors.New("unsupported message content")

// mediaPart is an image, audio clip, or video from an OpenAI content part. Data is base64 without a data URL prefix.
// URL is set instead of Data for images given by http(s) URL.
type mediaPart struct {
	Kind     string
	MimeType string
	Data     string
	URL      string
}

// contentPart is one entry of a message's content, in the order the client sent it. Exactly one of Text and Media is
// meaningful.
type contentPart struct {
	Text  string
	Media *mediaPart
}

// messageContentParts decodes the OpenAI content union into text and media parts. A plain string becomes one text
// part. Part types other than text, image_url, input_audio, and input_video are skipped.
func messageContentParts(raw json.RawMessage) ([]contentPart, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return []contentPart{{Text: s}}, nil
	}
	var items []struct {
		Type     string          `json:"type"`
		Text     string          `json:"text"`
		ImageURL json.RawMessage `json:"image_url"`
		Audio    *struct {
			Data   string `json:"data"`
			Format string `json:"format"`
		} `json:"input_audio"`
		Video *struct {
			Data   string `json:"data"`
			Format string `json:"format"`
		} `json:"input_video"`
	}
	if err := json.Unmarshal(raw, &items); err != nil {
		return nil, fmt.Errorf("decode message content: %w", err)
	}
	var out []contentPart
	for _, it := range items {
		switch it.Type {
		case "text":
			out = append(out, contentPart{Text: it.Text})
		case "image_url":
			url, err := imageURLValue(it.ImageURL)
			if err != nil {
				return nil, err
			}
			m, err := imageMedia(url)
			if err != nil {
				return nil, err
			}
			out = append(out, contentPart{Media: m})
		case "input_audio":
			if it.Audio == nil || it.Audio.Data == "" {
				return nil, fmt.Errorf("input_audio part has no data")
			}
			out = append(out, contentPart{Media: encodedMedia("audio", it.Audio.Data, audioMimeType(it.Audio.Format))})
		case "input_video":
			if it.Video == nil || it.Video.Data == "" {
				return nil, fmt.Errorf("input_video part has no data")
			}
			out = append(out, contentPart{Media: encodedMedia("video", it.Video.Data, videoMimeType(it.Video.Format))})
		}
	}
	return out, nil
}

// imageURLValue accepts both {"url": "..."} and a bare string.
func imageURLValue(raw json.RawMessage) (string, error) {
	var obj struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil && obj.URL != "" {
		return obj.URL, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil && s != "" {
		return s, nil
	}
	return "", fmt.Errorf("image_url part has no url")
}

func imageMedia(url string) (*mediaPart, error) {
	if strings.HasPrefix(url, "http://") || strings.HasPrefix(url, "https://") {
		return &mediaPart{Kind: "image", URL: url}, nil
	}
	mime, data, ok := parseDataURL(url)
	if !ok {
		return nil, fmt.Errorf("image_url must be an http(s) URL or a base64 data URL")
	}
	return &mediaPart{Kind: "image", MimeType: mime, Data: data}, nil
}

// encodedMedia takes base64 data that may also arrive as a data URL, whose MIME type then wins.
func encodedMedia(kind, data, mime string) *mediaPart {
	if m, d, ok := parseDataURL(data); ok {
		return &mediaPart{Kind: kind, MimeType: m, Data: d}
	}
	return &mediaPart{Kind: kind, MimeType: mime, Data: data}
}

func parseDataURL(s string) (mime, data string, ok bool) {
	rest, found := strings.CutPrefix(s, "data:")
	if !found {
		return "", "", false
	}
	header, payload, found := strings.Cut(rest, ",")
	if !found {
		return "", "", false
	}
	mime, base64, _ := strings.Cut(header, ";")
	if base64 != "base64" && !strings.HasSuffix(header, ";base64") {
		return "", "", false
	}
	return mime, payload, true
}

func audioMimeType(format string) string {
	switch strings.ToLower(format) {
	case "wav":
		return "audio/wav"
	case "mp3", "":
		return "audio/mpeg"
	}
	return "audio/" + strings.ToLower(format)
}

func videoMimeType(format string) string {
	switch strings.ToLower(format) {
	case "ogg":
		return "video/ogg"
	case "webm":
		return "video/webm"
	}
	return "video/mp4"
}

// partsText joins the text parts, the same text messageContentToText returns.
func partsText(parts []contentPart) string {
	var b strings.Builder
	for _, p := range parts {
		if p.Media == nil {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func unsupportedMedia(provider string, m *mediaPart) error {
	if m.URL != "" {
		return fmt.Errorf("%w: %s does not accept images by URL; send a base64 data URL", ErrUnsupportedContent, provider)
	}
	return fmt.Errorf("%w: %s does not accept %s input", ErrUnsupportedContent, provider, m.Kind)
}
