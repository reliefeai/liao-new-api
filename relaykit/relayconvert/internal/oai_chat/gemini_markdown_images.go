package oaichat

import (
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	relaymedia "github.com/QuantumNous/new-api/relaykit/relayconvert/internal/media"
	sharedgemini "github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/gemini"
)

// markdownImageLabelLimit bounds how much trailing text after "![" a streaming
// converter buffers while waiting for the "](" that would make it a markdown
// image. Longer runs cannot be a plausible alt label and are emitted as text.
const markdownImageLabelLimit = 256

// SplitGeminiMarkdownParts splits OpenAI chat text into Gemini parts, lifting
// markdown data-URI images (![alt](data:<mime>;base64,<data>)) into inlineData
// parts. Round-tripping Gemini responses through OpenAI chat turns inlineData
// into such markdown text; the reverse conversion must restore the standard
// inlineData shape.
//
// When allowPending is true (streaming), a trailing fragment that may still
// become a markdown data-URI image once more text arrives is returned as
// pending instead of being emitted as text. When strictImage is true (response
// side), only image/* data URIs with a plausible base64 payload become
// inlineData; anything else stays literal text so ordinary answers are not
// mangled. On decode failure the error is returned; callers decide whether to
// fail or keep the original text.
func SplitGeminiMarkdownParts(text string, allowPending, strictImage bool) (parts []dto.GeminiPart, pending string, err error) {
	appendText := func(value string) {
		if value == "" {
			return
		}
		if n := len(parts); n > 0 && parts[n-1].InlineData == nil {
			parts[n-1].Text += value
			return
		}
		parts = append(parts, dto.GeminiPart{Text: value})
	}
	for {
		rel := strings.Index(text, "](data:")
		if rel == -1 {
			if allowPending {
				if open, ok := pendingMarkdownDataImageStart(text); ok {
					appendText(text[:open])
					return parts, text[open:], nil
				}
			}
			appendText(text)
			return parts, "", nil
		}
		open := strings.LastIndex(text[:rel], "![")
		if open == -1 || strings.ContainsRune(text[open+2:rel], ']') {
			// Not a markdown image (e.g. a plain [media](data:...) link):
			// keep it as text and resume scanning after the matched prefix.
			appendText(text[:rel+len("](data:")])
			text = text[rel+len("](data:"):]
			continue
		}
		closeRel := strings.Index(text[rel+2:], ")")
		if closeRel == -1 {
			if allowPending {
				appendText(text[:open])
				return parts, text[open:], nil
			}
			appendText(text[:open])
			appendText(text[open:])
			return parts, "", nil
		}
		closeIdx := rel + 2 + closeRel
		dataURL := text[rel+2 : closeIdx]
		var mimeType, base64Data string
		if strictImage {
			var ok bool
			mimeType, base64Data, ok = parseGeminiImageDataURI(dataURL)
			if !ok {
				// Leave non-image or malformed markdown as ordinary text.
				appendText(text[:rel+len("](data:")])
				text = text[rel+len("](data:"):]
				continue
			}
		} else {
			var decodeErr error
			mimeType, base64Data, decodeErr = relaymedia.DecodeBase64FileData(dataURL)
			if decodeErr != nil {
				return nil, "", decodeErr
			}
		}
		appendText(text[:open])
		parts = append(parts, dto.GeminiPart{
			InlineData: &dto.GeminiInlineData{
				MimeType: mimeType,
				Data:     base64Data,
			},
		})
		text = text[closeIdx+1:]
	}
}

// parseGeminiImageDataURI validates a data:image/<type>;base64,<payload> URI
// without consulting the host media resolver. It is used on the response side
// so text-only answers that merely mention a data URI stay text.
func parseGeminiImageDataURI(dataURL string) (string, string, bool) {
	header, payload, found := strings.Cut(dataURL, ",")
	if !found || !isValidGeminiBase64Payload(payload) {
		return "", "", false
	}
	mediaType, isBase64 := strings.CutSuffix(strings.ToLower(header), ";base64")
	if !isBase64 {
		return "", "", false
	}
	mimeType, _, _ := strings.Cut(strings.TrimPrefix(mediaType, "data:"), ";")
	if !strings.HasPrefix(mimeType, "image/") || !sharedgemini.IsSupportedMimeType(mimeType) {
		return "", "", false
	}
	if mimeType == "image/jpg" {
		mimeType = "image/jpeg"
	}
	return mimeType, payload, true
}

func isValidGeminiBase64Payload(payload string) bool {
	if len(payload) == 0 || len(payload)%4 == 1 {
		return false
	}
	for i := range len(payload) {
		c := payload[i]
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=' {
			continue
		}
		return false
	}
	eq := strings.IndexByte(payload, '=')
	if eq == -1 {
		return true
	}
	if len(payload)%4 != 0 {
		return false
	}
	return eq == len(payload)-1 || (eq == len(payload)-2 && payload[len(payload)-1] == '=')
}

// pendingMarkdownDataImageStart reports the offset of a trailing "![" that may
// still become a markdown data-URI image once more text arrives.
func pendingMarkdownDataImageStart(text string) (int, bool) {
	open := strings.LastIndex(text, "![")
	if open == -1 {
		return 0, false
	}
	rest := text[open+2:]
	closeAlt := strings.IndexByte(rest, ']')
	if closeAlt == -1 {
		return open, len(text)-open <= markdownImageLabelLimit
	}
	afterAlt := rest[closeAlt+1:]
	if afterAlt == "" {
		// A later chunk may still supply "](".
		return open, true
	}
	if afterAlt[0] != '(' {
		return 0, false
	}
	afterParen := afterAlt[1:]
	// Either a partial "data:" prefix or a data URI still waiting for its
	// closing ")".
	return open, strings.HasPrefix("data:", afterParen) || strings.HasPrefix(afterParen, "data:")
}

// markdownStreamFastPathMin is the buffered size after which a pending markdown
// candidate that already contains "](data:" is only accumulated until its
// closing ")" arrives, instead of re-scanning the whole buffer on every chunk.
const markdownStreamFastPathMin = 512

// chatToGeminiPendingText holds text buffered between OpenAI chat stream
// chunks for one choice. waitingCloseParen means the buffer already contains
// "](data:" with no ")" yet, so new chunks only need to be appended until the
// payload closes.
type chatToGeminiPendingText struct {
	buf               []byte
	waitingCloseParen bool
}

func newChatToGeminiPendingText(text string) *chatToGeminiPendingText {
	return &chatToGeminiPendingText{
		buf: []byte(text),
		waitingCloseParen: len(text) >= markdownStreamFastPathMin &&
			strings.Contains(text, "](data:") &&
			!strings.Contains(text, ")"),
	}
}
