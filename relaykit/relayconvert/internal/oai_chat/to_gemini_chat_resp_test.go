package oaichat

import (
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestResponseOpenAI2GeminiMapsTextToolFinishReasonAndUsage(t *testing.T) {
	msg := dto.Message{
		Role:    "assistant",
		Content: "hello",
	}
	msg.SetToolCalls([]dto.ToolCallRequest{
		{
			ID:   "call_1",
			Type: "function",
			Function: dto.FunctionRequest{
				Name:      "lookup",
				Arguments: `{"q":"x"}`,
			},
		},
	})

	resp := ResponseOpenAI2Gemini(&dto.OpenAITextResponse{
		Model: "gpt-test",
		Choices: []dto.OpenAITextResponseChoice{
			{
				Index:        2,
				Message:      msg,
				FinishReason: "length",
			},
		},
		Usage: dto.Usage{
			PromptTokens:     11,
			CompletionTokens: 5,
			TotalTokens:      16,
		},
	}, nil)

	assert.Equal(t, 11, resp.UsageMetadata.PromptTokenCount)
	assert.Equal(t, 5, resp.UsageMetadata.CandidatesTokenCount)
	assert.Equal(t, 16, resp.UsageMetadata.TotalTokenCount)
	require.NotNil(t, resp.UsageMetadata.BillingUsage)
	require.NotNil(t, resp.UsageMetadata.BillingUsage.OpenAIUsage)
	assert.Equal(t, dto.BillingUsageSourceOAIChat, resp.UsageMetadata.BillingUsage.Source)
	assert.Equal(t, dto.BillingUsageSemanticOpenAI, resp.UsageMetadata.BillingUsage.Semantic)
	assert.Equal(t, 11, resp.UsageMetadata.BillingUsage.OpenAIUsage.PromptTokens)
	assert.Equal(t, 5, resp.UsageMetadata.BillingUsage.OpenAIUsage.CompletionTokens)
	assert.Equal(t, 16, resp.UsageMetadata.BillingUsage.OpenAIUsage.TotalTokens)
	assert.Nil(t, resp.UsageMetadata.BillingUsage.OpenAIUsage.BillingUsage)
	require.Len(t, resp.Candidates, 1)
	assert.Equal(t, int64(2), resp.Candidates[0].Index)
	require.NotNil(t, resp.Candidates[0].FinishReason)
	assert.Equal(t, "MAX_TOKENS", *resp.Candidates[0].FinishReason)
	require.Len(t, resp.Candidates[0].Content.Parts, 2)
	assert.Equal(t, "hello", resp.Candidates[0].Content.Parts[0].Text)
	require.NotNil(t, resp.Candidates[0].Content.Parts[1].FunctionCall)
	assert.Equal(t, "lookup", resp.Candidates[0].Content.Parts[1].FunctionCall.FunctionName)
	assert.Equal(t, map[string]any{"q": "x"}, resp.Candidates[0].Content.Parts[1].FunctionCall.Arguments)
}

func TestStreamResponseOpenAI2GeminiMapsToolCallFinishReasonAndUsage(t *testing.T) {
	resp := StreamResponseOpenAI2Gemini(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index:        1,
				FinishReason: geminiRespPtr("tool_calls"),
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					ToolCalls: []dto.ToolCallResponse{
						{
							Type: "function",
							Function: dto.FunctionResponse{
								Name:      "lookup",
								Arguments: `{"q":"x"}`,
							},
						},
					},
				},
			},
		},
		Usage: &dto.Usage{
			PromptTokens:     13,
			CompletionTokens: 8,
			TotalTokens:      21,
		},
	}, &convmeta.Values{})

	require.NotNil(t, resp)
	assert.Equal(t, 13, resp.UsageMetadata.PromptTokenCount)
	assert.Equal(t, 8, resp.UsageMetadata.CandidatesTokenCount)
	assert.Equal(t, 21, resp.UsageMetadata.TotalTokenCount)
	require.NotNil(t, resp.UsageMetadata.BillingUsage)
	require.NotNil(t, resp.UsageMetadata.BillingUsage.OpenAIUsage)
	assert.Equal(t, 13, resp.UsageMetadata.BillingUsage.OpenAIUsage.PromptTokens)
	assert.Equal(t, 8, resp.UsageMetadata.BillingUsage.OpenAIUsage.CompletionTokens)
	require.Len(t, resp.Candidates, 1)
	assert.Equal(t, int64(1), resp.Candidates[0].Index)
	require.NotNil(t, resp.Candidates[0].FinishReason)
	assert.Equal(t, "STOP", *resp.Candidates[0].FinishReason)
	require.Len(t, resp.Candidates[0].Content.Parts, 1)
	require.NotNil(t, resp.Candidates[0].Content.Parts[0].FunctionCall)
	assert.Equal(t, "lookup", resp.Candidates[0].Content.Parts[0].FunctionCall.FunctionName)
	assert.Equal(t, map[string]any{"q": "x"}, resp.Candidates[0].Content.Parts[0].FunctionCall.Arguments)
}

func geminiRespPtr[T any](value T) *T {
	return &value
}

func TestResponseOpenAI2GeminiConvertsMarkdownDataURIImagesToInlineData(t *testing.T) {
	resp := ResponseOpenAI2Gemini(&dto.OpenAITextResponse{
		Choices: []dto.OpenAITextResponseChoice{{
			Index: 0,
			Message: dto.Message{
				Role:    "assistant",
				Content: "前文 ![图 (1)](data:image/jpeg;base64,/9j/AAA=) 中 ![image](data:image/png;base64,aGVsbG8=) 后文",
			},
			FinishReason: "stop",
		}},
	}, nil)

	require.Len(t, resp.Candidates, 1)
	parts := resp.Candidates[0].Content.Parts
	require.Len(t, parts, 5)
	assert.Equal(t, "前文 ", parts[0].Text)
	assert.Nil(t, parts[0].InlineData)
	require.NotNil(t, parts[1].InlineData)
	assert.Equal(t, "image/jpeg", parts[1].InlineData.MimeType)
	assert.Equal(t, "/9j/AAA=", parts[1].InlineData.Data)
	assert.Equal(t, "", parts[1].Text)
	assert.Equal(t, " 中 ", parts[2].Text)
	require.NotNil(t, parts[3].InlineData)
	assert.Equal(t, "image/png", parts[3].InlineData.MimeType)
	assert.Equal(t, "aGVsbG8=", parts[3].InlineData.Data)
	assert.Equal(t, " 后文", parts[4].Text)
}

func TestResponseOpenAI2GeminiKeepsNonImageMarkdownAsSingleTextPart(t *testing.T) {
	const content = "图 ![alt](https://example.com/a.png) 和 [link](data:text/plain,hi) " +
		"![doc](data:text/plain;base64,aGVsbG8=) ![bad](data:image/png;base64,not!base64) " +
		"![bad](data:image/jpeg;base64,not-a-valid-url)"
	resp := ResponseOpenAI2Gemini(&dto.OpenAITextResponse{
		Choices: []dto.OpenAITextResponseChoice{{
			Index:        0,
			Message:      dto.Message{Role: "assistant", Content: content},
			FinishReason: "stop",
		}},
	}, nil)

	require.Len(t, resp.Candidates, 1)
	parts := resp.Candidates[0].Content.Parts
	require.Len(t, parts, 1)
	assert.Equal(t, content, parts[0].Text)
	assert.Nil(t, parts[0].InlineData)
}

func TestStreamResponseOpenAI2GeminiConvertsMarkdownImageInChunk(t *testing.T) {
	resp := StreamResponseOpenAI2Gemini(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{{
			Index: 0,
			Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
				Content: geminiRespPtr("![image](data:image/jpeg;base64,/9j/AAA=)"),
			},
		}},
	}, &convmeta.Values{})

	require.NotNil(t, resp)
	require.Len(t, resp.Candidates, 1)
	parts := resp.Candidates[0].Content.Parts
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "image/jpeg", parts[0].InlineData.MimeType)
	assert.Equal(t, "/9j/AAA=", parts[0].InlineData.Data)
	assert.Equal(t, "", parts[0].Text)
}

func TestChatToGeminiStreamStateConvertsMarkdownImageAcrossChunks(t *testing.T) {
	state := NewChatToGeminiStreamState()
	info := &convmeta.Values{}

	chunk1, err := state.ConvertChunk(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{{
			Index: 0,
			Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
				Content: geminiRespPtr("看图 ![image](data:image/png;base64,aGVs"),
			},
		}},
	}, info)
	require.NoError(t, err)
	require.Len(t, chunk1, 1)
	require.Len(t, chunk1[0].Candidates, 1)
	// The partial markdown image stays buffered; the leading text is emitted.
	parts := chunk1[0].Candidates[0].Content.Parts
	require.Len(t, parts, 1)
	assert.Equal(t, "看图 ", parts[0].Text)

	chunk2, err := state.ConvertChunk(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{{
			Index: 0,
			Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
				Content: geminiRespPtr("bG8=) 完"),
			},
		}},
	}, info)
	require.NoError(t, err)
	require.Len(t, chunk2, 1)
	parts = chunk2[0].Candidates[0].Content.Parts
	require.Len(t, parts, 2)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "image/png", parts[0].InlineData.MimeType)
	assert.Equal(t, "aGVsbG8=", parts[0].InlineData.Data)
	assert.Equal(t, " 完", parts[1].Text)

	finish := "stop"
	chunk3, err := state.ConvertChunk(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{{
			Index:        0,
			Delta:        dto.ChatCompletionsStreamResponseChoiceDelta{Content: geminiRespPtr(" ![未完成")},
			FinishReason: &finish,
		}},
	}, info)
	require.NoError(t, err)
	require.Len(t, chunk3, 1)
	require.NotNil(t, chunk3[0].Candidates[0].FinishReason)
	parts = chunk3[0].Candidates[0].Content.Parts
	require.Len(t, parts, 1)
	assert.Equal(t, " ![未完成", parts[0].Text)
}

func TestChatToGeminiStreamStateEmitsNonImageMarkdownImmediately(t *testing.T) {
	state := NewChatToGeminiStreamState()
	info := &convmeta.Values{}

	chunk, err := state.ConvertChunk(&dto.ChatCompletionsStreamResponse{
		Choices: []dto.ChatCompletionsStreamResponseChoice{{
			Index: 0,
			Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
				Content: geminiRespPtr("示例 ![alt] 文本"),
			},
		}},
	}, info)
	require.NoError(t, err)
	require.Len(t, chunk, 1)
	parts := chunk[0].Candidates[0].Content.Parts
	require.Len(t, parts, 1)
	assert.Equal(t, "示例 ![alt] 文本", parts[0].Text)
}

func TestChatToGeminiStreamStateConvertsLargeMarkdownPayloadSplitAcrossChunks(t *testing.T) {
	payload := strings.Repeat("QUJD", 300) // 1200 base64 chars, above the fast-path threshold
	markdown := "![image](data:image/png;base64," + payload + ")"

	state := NewChatToGeminiStreamState()
	info := &convmeta.Values{}
	var allParts []dto.GeminiPart
	for off := 0; off < len(markdown); off += 64 {
		end := min(off+64, len(markdown))
		chunks, err := state.ConvertChunk(&dto.ChatCompletionsStreamResponse{
			Choices: []dto.ChatCompletionsStreamResponseChoice{{
				Index: 0,
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					Content: geminiRespPtr(markdown[off:end]),
				},
			}},
		}, info)
		require.NoError(t, err)
		for _, chunk := range chunks {
			allParts = append(allParts, chunk.Candidates[0].Content.Parts...)
		}
	}

	require.Len(t, allParts, 1)
	require.NotNil(t, allParts[0].InlineData)
	assert.Equal(t, "image/png", allParts[0].InlineData.MimeType)
	assert.Equal(t, payload, allParts[0].InlineData.Data)
}
