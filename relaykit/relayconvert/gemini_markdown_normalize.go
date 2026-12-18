package relayconvert

import (
	"bytes"
	"strconv"

	"github.com/QuantumNous/new-api/relaykit/dto"
	oaichat "github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	kitutil "github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

const geminiMarkdownImageMarker = "](data:"

// NormalizeGeminiChatResponseMarkdownImages rewrites markdown data-URI images
// embedded in Gemini native response text parts into standard inlineData parts.
// It is a passthrough safety net for upstream channels that wrap generated
// images as `![alt](data:image/...;base64,...)` text instead of inlineData.
//
// The fast path returns body unchanged when the marker is absent (one linear
// scan, zero allocation). Only the affected candidates' parts arrays are
// rewritten via gjson/sjson, so every other field in the response is preserved
// byte-for-byte.
func NormalizeGeminiChatResponseMarkdownImages(body []byte) []byte {
	if !bytes.Contains(body, []byte(geminiMarkdownImageMarker)) {
		return body
	}
	candidates := gjson.GetBytes(body, "candidates")
	if !candidates.IsArray() {
		return body
	}
	state := geminiMarkdownPartsState{}
	out := body
	changed := false
	candidates.ForEach(func(ci, cand gjson.Result) bool {
		parts := cand.Get("content.parts")
		if !parts.IsArray() {
			return true
		}
		newParts, ok, _ := state.normalizeParts(parts, "", false, false)
		if !ok {
			return true
		}
		updated, err := sjson.SetRawBytes(out, "candidates."+ci.String()+".content.parts", newParts)
		if err != nil {
			return true
		}
		out = updated
		changed = true
		return true
	})
	if !changed {
		return body
	}
	return out
}

// GeminiMarkdownStreamNormalizer normalizes streamed Gemini native response
// chunks (SSE data payloads), buffering a partial markdown image that spans
// chunk boundaries. Chunks without the marker and without buffered text are
// returned unchanged.
type GeminiMarkdownStreamNormalizer struct {
	pending map[string]string
}

func NewGeminiMarkdownStreamNormalizer() *GeminiMarkdownStreamNormalizer {
	return &GeminiMarkdownStreamNormalizer{}
}

// NormalizeChunk rewrites one Gemini response chunk. It returns nil when the
// chunk only carried text still buffered as a partial markdown image and
// nothing else needs to be sent to the client.
func (n *GeminiMarkdownStreamNormalizer) NormalizeChunk(data []byte) []byte {
	if n == nil {
		return data
	}
	hasPending := len(n.pending) > 0
	if !hasPending && !bytes.Contains(data, []byte(geminiMarkdownImageMarker)) {
		return data
	}
	candidates := gjson.GetBytes(data, "candidates")
	if !candidates.IsArray() {
		return data
	}
	out := data
	changed := false
	meaningful := gjson.GetBytes(data, "usageMetadata").Exists() ||
		gjson.GetBytes(data, "promptFeedback").Exists() ||
		gjson.GetBytes(data, "modelVersion").Exists()
	candidates.ForEach(func(ci, cand gjson.Result) bool {
		key := cand.Get("index").String()
		if key == "" {
			key = ci.String()
		}
		finishReason := cand.Get("finishReason").String()
		parts := cand.Get("content.parts")
		if !parts.IsArray() {
			if finishReason != "" && n.pending[key] != "" {
				flush := []dto.GeminiPart{{Text: n.pending[key]}}
				delete(n.pending, key)
				if raw, err := kitutil.Marshal(flush); err == nil {
					if updated, setErr := sjson.SetRawBytes(out, "candidates."+ci.String()+".content.parts", raw); setErr == nil {
						out = updated
						changed = true
						meaningful = true
					}
				}
			}
			if finishReason != "" {
				meaningful = true
			}
			return true
		}
		newParts, ok, emitted := n.normalizeParts(parts, key, true, finishReason != "")
		if ok {
			if updated, err := sjson.SetRawBytes(out, "candidates."+ci.String()+".content.parts", newParts); err == nil {
				out = updated
				changed = true
			}
		}
		if emitted || finishReason != "" {
			meaningful = true
		}
		return true
	})
	if !changed {
		return data
	}
	if !meaningful {
		return nil
	}
	return out
}

func (n *GeminiMarkdownStreamNormalizer) normalizeParts(parts gjson.Result, key string, allowPending, flushPending bool) ([]byte, bool, bool) {
	state := geminiMarkdownPartsState{pending: n.pending}
	newParts, changed, emitted := state.normalizeParts(parts, key, allowPending, flushPending)
	n.pending = state.pending
	return newParts, changed, emitted
}

// Flush returns a final chunk carrying text still buffered as an incomplete
// markdown image, or nil when nothing is pending.
func (n *GeminiMarkdownStreamNormalizer) Flush() []byte {
	if n == nil || len(n.pending) == 0 {
		return nil
	}
	candidates := make([]any, 0, len(n.pending))
	for key, text := range n.pending {
		index, err := strconv.Atoi(key)
		if err != nil {
			index = 0
		}
		candidates = append(candidates, map[string]any{
			"index": index,
			"content": map[string]any{
				"role":  "model",
				"parts": []dto.GeminiPart{{Text: text}},
			},
		})
	}
	n.pending = nil
	raw, err := kitutil.Marshal(map[string]any{"candidates": candidates})
	if err != nil {
		return nil
	}
	return raw
}

type geminiMarkdownPartsState struct {
	pending map[string]string
}

// normalizeParts rewrites a candidate's parts array. It returns changed=false
// when the array can be kept as-is. When flushPending is true, text buffered
// for the candidate is appended as a trailing text part (finish chunk).
func (s *geminiMarkdownPartsState) normalizeParts(parts gjson.Result, key string, allowPending, flushPending bool) (newParts []byte, changed bool, emitted bool) {
	var buf bytes.Buffer
	buf.WriteByte('[')
	count := 0
	writeSep := func() {
		if count > 0 {
			buf.WriteByte(',')
		}
	}
	writeRaw := func(raw string) {
		writeSep()
		buf.WriteString(raw)
		count++
		emitted = true
	}

	parts.ForEach(func(_, part gjson.Result) bool {
		textResult := part.Get("text")
		if !textResult.Exists() || textResult.Type != gjson.String || part.Get("thought").Bool() {
			writeRaw(part.Raw)
			return true
		}
		text := textResult.String()
		pending := ""
		if s.pending != nil {
			pending = s.pending[key]
			delete(s.pending, key)
		}
		combined := pending + text
		if combined == "" {
			writeRaw(part.Raw)
			return true
		}
		outParts, rest, err := oaichat.SplitGeminiMarkdownParts(combined, allowPending, true)
		if err != nil {
			outParts, rest = []dto.GeminiPart{{Text: combined}}, ""
		}
		if rest != "" {
			if s.pending == nil {
				s.pending = make(map[string]string)
			}
			s.pending[key] = rest
		}
		if pending == "" && rest == "" && len(outParts) == 1 && outParts[0].InlineData == nil && outParts[0].Text == text {
			writeRaw(part.Raw)
			return true
		}
		changed = true
		extras := geminiPartExtras(part)
		for i := range outParts {
			raw, marshalErr := kitutil.Marshal(outParts[i])
			if marshalErr != nil {
				raw = []byte(`{"text":` + strconv.Quote(combined) + `}`)
			}
			if i == 0 {
				for _, extra := range extras {
					if updated, setErr := sjson.SetRawBytes(raw, extra[0], []byte(extra[1])); setErr == nil {
						raw = updated
					}
				}
			}
			writeSep()
			buf.Write(raw)
			count++
			emitted = true
		}
		return true
	})

	if flushPending && s.pending != nil && s.pending[key] != "" {
		raw, err := kitutil.Marshal(dto.GeminiPart{Text: s.pending[key]})
		delete(s.pending, key)
		if err == nil {
			writeRaw(string(raw))
			changed = true
		}
	}
	if !changed {
		return nil, false, emitted
	}
	buf.WriteByte(']')
	return buf.Bytes(), true, emitted
}

// geminiPartExtras collects the original part's fields other than "text" so
// they can be carried over to the first generated part.
func geminiPartExtras(part gjson.Result) [][2]string {
	var extras [][2]string
	part.ForEach(func(k, v gjson.Result) bool {
		if k.String() != "text" {
			extras = append(extras, [2]string{k.String(), v.Raw})
		}
		return true
	})
	return extras
}
