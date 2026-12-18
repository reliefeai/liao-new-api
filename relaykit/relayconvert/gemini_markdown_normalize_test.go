package relayconvert

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestNormalizeGeminiChatResponseMarkdownImages(t *testing.T) {
	body := []byte(`{"candidates":[{"content":{"role":"model","parts":[` +
		`{"text":"前文 ![image](data:image/jpeg;base64,/9j/AAA=) 后文"},` +
		`{"toolCall":{"id":"call_1","toolType":"MEDIA_PROCESSING"}}]},` +
		`"finishReason":"STOP","index":0}],` +
		`"modelVersion":"gemini-test","usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":7,"totalTokenCount":12}}`)

	out := NormalizeGeminiChatResponseMarkdownImages(body)
	require.NotEqual(t, string(body), string(out))

	parts := gjson.GetBytes(out, "candidates.0.content.parts")
	require.Len(t, parts.Array(), 4)
	assert.Equal(t, "前文 ", parts.Get("0.text").String())
	assert.Equal(t, "image/jpeg", parts.Get("1.inlineData.mimeType").String())
	assert.Equal(t, "/9j/AAA=", parts.Get("1.inlineData.data").String())
	assert.Equal(t, " 后文", parts.Get("2.text").String())
	assert.Equal(t, "MEDIA_PROCESSING", parts.Get("3.toolCall.toolType").String())
	assert.Equal(t, "STOP", gjson.GetBytes(out, "candidates.0.finishReason").String())
	assert.Equal(t, "gemini-test", gjson.GetBytes(out, "modelVersion").String())
	assert.Equal(t, int64(12), gjson.GetBytes(out, "usageMetadata.totalTokenCount").Int())
}

func TestNormalizeGeminiChatResponseMarkdownImagesFastPathAndThought(t *testing.T) {
	plain := []byte(`{"candidates":[{"content":{"parts":[{"text":"普通回答"}]}}]}`)
	out := NormalizeGeminiChatResponseMarkdownImages(plain)
	assert.Equal(t, string(plain), string(out))
	assert.Same(t, &plain[0], &out[0], "fast path must not copy or re-encode")

	thought := []byte(`{"candidates":[{"content":{"parts":[{"text":"示例 ![x](data:image/png;base64,aGVsbG8=)","thought":true}]}}]}`)
	out = NormalizeGeminiChatResponseMarkdownImages(thought)
	assert.Equal(t, string(thought), string(out))
}

func TestGeminiMarkdownStreamNormalizerBuffersAcrossChunks(t *testing.T) {
	normalizer := NewGeminiMarkdownStreamNormalizer()

	chunk1 := []byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"![image](data:image/png;base64,aGVs"}]},"index":0}]}`)
	assert.Nil(t, normalizer.NormalizeChunk(chunk1), "chunk carrying only a buffered partial image is held back")

	chunk2 := []byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"bG8=) 完"}]},"index":0}]}`)
	out := normalizer.NormalizeChunk(chunk2)
	require.NotNil(t, out)
	parts := gjson.GetBytes(out, "candidates.0.content.parts")
	require.Len(t, parts.Array(), 2)
	assert.Equal(t, "image/png", parts.Get("0.inlineData.mimeType").String())
	assert.Equal(t, "aGVsbG8=", parts.Get("0.inlineData.data").String())
	assert.Equal(t, " 完", parts.Get("1.text").String())

	finish := []byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":" ![未完成"}]},"index":0,"finishReason":"STOP"}]}`)
	out = normalizer.NormalizeChunk(finish)
	require.NotNil(t, out)
	parts = gjson.GetBytes(out, "candidates.0.content.parts")
	require.Len(t, parts.Array(), 1)
	assert.Equal(t, " ![未完成", parts.Get("0.text").String())
	assert.Equal(t, "STOP", gjson.GetBytes(out, "candidates.0.finishReason").String())
	assert.Nil(t, normalizer.Flush())
}

func TestGeminiMarkdownStreamNormalizerFastPathAndFlush(t *testing.T) {
	normalizer := NewGeminiMarkdownStreamNormalizer()
	plain := []byte(`{"candidates":[{"content":{"parts":[{"text":"hello"}]},"index":0}]}`)
	out := normalizer.NormalizeChunk(plain)
	assert.Equal(t, string(plain), string(out))
	assert.Same(t, &plain[0], &out[0], "fast path must not copy or re-encode")

	partial := []byte(`{"candidates":[{"content":{"parts":[{"text":"![x](data:image/png;base64,aGVs"}]},"index":0}]}`)
	assert.Nil(t, normalizer.NormalizeChunk(partial))
	flushed := normalizer.Flush()
	require.NotNil(t, flushed)
	assert.Equal(t, "![x](data:image/png;base64,aGVs", gjson.GetBytes(flushed, "candidates.0.content.parts.0.text").String())
	assert.Nil(t, normalizer.Flush())
}
