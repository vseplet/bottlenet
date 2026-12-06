package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/vseplet/bottlenet/internal/inkling2"
	"github.com/vseplet/bottlenet/internal/tokenizer"
)

func loadTestTokenizer(t *testing.T) *tokenizer.TextTokenizer {
	t.Helper()
	tokPath := "../../models/Inkling-2-Mini/tokenizer.json"
	if _, err := os.Stat(tokPath); err != nil {
		t.Skip("tokenizer not present")
	}
	tok, err := tokenizer.LoadTextTokenizer(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// mockChatModel implements chatModel and records KV cache reuse / re-prefill behavior.
type mockChatModel struct {
	pos          int
	prefillCalls [][]int
	resetCount   int
	restoreCount int
	captureCount int
	checkpoints  map[*inkling2.KVCheckpoint]int
	stepQueue    []int
	savedQueue   []int
	vocabSize    int
}

func newMockChatModel(vocabSize int) *mockChatModel {
	if vocabSize <= tokModelEndSampling {
		vocabSize = tokModelEndSampling + 1
	}
	return &mockChatModel{
		vocabSize:   vocabSize,
		checkpoints: make(map[*inkling2.KVCheckpoint]int),
	}
}

func (m *mockChatModel) logitsForNext() []float32 {
	nextTok := tokModelEndSampling
	if len(m.stepQueue) > 0 {
		nextTok = m.stepQueue[0]
		m.stepQueue = m.stepQueue[1:]
	}
	out := make([]float32, m.vocabSize)
	out[nextTok] = 10.0
	return out
}

func (m *mockChatModel) Pos() int { return m.pos }

func (m *mockChatModel) Reset() {
	m.pos = 0
	m.resetCount++
}

func (m *mockChatModel) PrefillContext(_ context.Context, tokens []int, _ func(done, total int) error) ([]float32, error) {
	cp := make([]int, len(tokens))
	copy(cp, tokens)
	m.prefillCalls = append(m.prefillCalls, cp)
	m.pos += len(tokens)
	return m.logitsForNext(), nil
}

func (m *mockChatModel) Step(_ int) ([]float32, error) {
	m.pos++
	return m.logitsForNext(), nil
}

func (m *mockChatModel) VerifyBatchGPU(tokens []int) ([][]float32, error) {
	out := make([][]float32, len(tokens))
	for i := range tokens {
		m.pos++
		out[i] = m.logitsForNext()
	}
	return out, nil
}

func (m *mockChatModel) Snapshot(_ int) inkling2.ModelSnapshot {
	m.savedQueue = append([]int(nil), m.stepQueue...)
	return inkling2.ModelSnapshot{}
}
func (m *mockChatModel) Rollback(_ inkling2.ModelSnapshot, acceptLen int) {
	if acceptLen <= len(m.savedQueue) {
		m.stepQueue = append([]int(nil), m.savedQueue[acceptLen:]...)
	}
}
func (m *mockChatModel) CaptureKV() *inkling2.KVCheckpoint {
	m.captureCount++
	cp := &inkling2.KVCheckpoint{}
	m.checkpoints[cp] = m.pos
	return cp
}
func (m *mockChatModel) RestoreKV(cp *inkling2.KVCheckpoint) {
	m.restoreCount++
	if cp != nil {
		m.pos = m.checkpoints[cp]
	}
}

func postChatCompletion(t *testing.T, srv *apiServer, body map[string]any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(raw))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.handleChatCompletions(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
	}
	var resp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v (%s)", err, rec.Body.String())
	}
	return resp
}

func TestOpenAIAPISessionPersistenceAndNoRePrefill(t *testing.T) {
	tok := loadTestTokenizer(t)
	mock := newMockChatModel(tokModelEndSampling + 16)
	srv := &apiServer{
		m:            mock,
		tok:          tok,
		eos:          tokModelEndSampling,
		defaultThink: "0",
		defaultMaxN:  64,
		maxCtx:       200000,
	}

	// Build a realistic >= 2048-token OpenCode-like system + user prompt.
	bigContext := strings.Repeat("func example(x int) int { return x + 1 }\n", 260)
	reply1IDs, err := tok.Encode("OK")
	if err != nil {
		t.Fatal(err)
	}
	mock.stepQueue = append(append([]int(nil), reply1IDs...), tokModelEndSampling)

	resp1 := postChatCompletion(t, srv, map[string]any{
		"model":  "inkling2-mini",
		"stream": false,
		"messages": []map[string]any{
			{"role": "system", "content": "You are a coding assistant."},
			{"role": "user", "content": bigContext},
		},
	})
	if len(mock.prefillCalls) != 1 {
		t.Fatalf("turn 1 prefill calls = %d, want 1", len(mock.prefillCalls))
	}
	turn1PromptLen := len(mock.prefillCalls[0])
	if turn1PromptLen < minAnchorSessionLen {
		t.Fatalf("expected turn 1 prompt >= %d, got %d", minAnchorSessionLen, turn1PromptLen)
	}
	choices1 := resp1["choices"].([]any)
	msg1 := choices1[0].(map[string]any)["message"].(map[string]any)
	if got := msg1["content"].(string); got != "OK" {
		t.Fatalf("turn 1 content = %q, want %q", got, "OK")
	}

	// 1. Short OpenAI side-request (e.g., title generation) must NOT clobber the main session anchor.
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":    "inkling2-mini",
		"stream":   false,
		"messages": []map[string]any{{"role": "user", "content": "Summarize title in 3 words."}},
	})
	if mock.resetCount != 2 {
		t.Fatalf("expected reset on side request, resetCount=%d", mock.resetCount)
	}

	// 2. Turn 2 of the main conversation must rewind to anchor and only prefill the new delta,
	// NEVER re-prefilling the ~2048+ token history from 0.
	doneIDs, err := tok.Encode("Done")
	if err != nil {
		t.Fatal(err)
	}
	mock.stepQueue = append(append([]int(nil), doneIDs...), tokModelEndSampling)
	_ = postChatCompletion(t, srv, map[string]any{
		"model":  "inkling2-mini",
		"stream": false,
		"messages": []map[string]any{
			{"role": "system", "content": "You are a coding assistant."},
			{"role": "user", "content": bigContext},
			{"role": "assistant", "content": "OK"},
			{"role": "user", "content": "Now add a unit test."},
		},
	})
	if mock.restoreCount != 1 {
		t.Fatalf("turn 2 should RestoreKV(anchor), restoreCount=%d", mock.restoreCount)
	}
	if mock.resetCount != 2 {
		t.Fatalf("turn 2 should NOT Reset(), resetCount=%d", mock.resetCount)
	}
	turn2Prefilled := len(mock.prefillCalls[len(mock.prefillCalls)-1])
	if turn2Prefilled >= 100 {
		t.Fatalf("turn 2 re-prefilled too many tokens (%d); history was not reused!", turn2Prefilled)
	}

	// 3. Turn 3 extending Turn 2 must reuse Turn 2's anchor/cache (zero resets, tiny delta).
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":  "inkling2-mini",
		"stream": false,
		"messages": []map[string]any{
			{"role": "system", "content": "You are a coding assistant."},
			{"role": "user", "content": bigContext},
			{"role": "assistant", "content": "OK"},
			{"role": "user", "content": "Now add a unit test."},
			{"role": "assistant", "content": "Done"},
			{"role": "user", "content": "Looks good."},
		},
	})
	if mock.resetCount != 2 {
		t.Fatalf("turn 3 should NOT Reset() (reset=%d restore=%d)", mock.resetCount, mock.restoreCount)
	}
	turn3Prefilled := len(mock.prefillCalls[len(mock.prefillCalls)-1])
	if turn3Prefilled >= 50 {
		t.Fatalf("turn 3 re-prefilled too many tokens (%d)", turn3Prefilled)
	}
}

func TestOpenAIAPIToolCallSessionReuse(t *testing.T) {
	tok := loadTestTokenizer(t)
	mock := newMockChatModel(tokInvokeToolText + 16)
	srv := &apiServer{
		m:            mock,
		tok:          tok,
		eos:          tokModelEndSampling,
		defaultThink: "0",
		defaultMaxN:  64,
		maxCtx:       200000,
	}

	tools := []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "bash",
				"description": "Run shell command",
				"parameters": map[string]any{
					"type":       "object",
					"properties": map[string]any{"cmd": map[string]any{"type": "string"}},
					"required":   []string{"cmd"},
				},
			},
		},
	}

	bigContext := strings.Repeat("codebase context line\n", 450)
	payload, err := tok.Encode(`{"name":"bash","args":{"cmd":"go test"}}`)
	if err != nil {
		t.Fatal(err)
	}
	var seq []int
	seq = append(seq, tokInvokeToolJSON)
	seq = append(seq, payload...)
	seq = append(seq, tokEndMessage, tokModelEndSampling)
	mock.stepQueue = seq

	resp1 := postChatCompletion(t, srv, map[string]any{
		"model":  "inkling2-mini",
		"tools":  tools,
		"stream": false,
		"messages": []map[string]any{
			{"role": "user", "content": bigContext},
		},
	})
	choice1 := resp1["choices"].([]any)[0].(map[string]any)
	if choice1["finish_reason"] != "tool_calls" {
		t.Fatalf("finish_reason = %v, want tool_calls", choice1["finish_reason"])
	}
	toolCalls := choice1["message"].(map[string]any)["tool_calls"].([]any)
	callID := toolCalls[0].(map[string]any)["id"].(string)

	// Next turn with tool result must reuse anchor from turn 1 without Reset().
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":  "inkling2-mini",
		"tools":  tools,
		"stream": false,
		"messages": []map[string]any{
			{"role": "user", "content": bigContext},
			{
				"role":       "assistant",
				"content":    nil,
				"tool_calls": toolCalls,
			},
			{
				"role":         "tool",
				"tool_call_id": callID,
				"content":      "PASS",
			},
		},
	})
	if mock.resetCount != 1 {
		t.Fatalf("tool result turn should not Reset(), resetCount=%d", mock.resetCount)
	}
	turn2Prefilled := len(mock.prefillCalls[len(mock.prefillCalls)-1])
	if turn2Prefilled >= 100 {
		t.Fatalf("tool result turn re-prefilled too many tokens (%d)", turn2Prefilled)
	}
}

func TestOpenAIAPINewSmallerSessionReplacesLargerOldAnchor(t *testing.T) {
	tok := loadTestTokenizer(t)
	mock := newMockChatModel(tokModelEndSampling + 16)
	srv := &apiServer{
		m:            mock,
		tok:          tok,
		eos:          tokModelEndSampling,
		defaultThink: "0",
		defaultMaxN:  64,
		maxCtx:       200000,
	}

	// Simulate an old 5000-token conversation already pinned as anchor.
	oldContext := strings.Repeat("old conversation history line\n", 900)
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":    "inkling2-mini",
		"messages": []map[string]any{{"role": "user", "content": oldContext}},
	})
	oldAnchorLen := len(srv.anchorTokens)

	// Start a brand-new ~2300-token conversation (shorter than oldAnchorLen, >= minAnchorSessionLen).
	newContext := strings.Repeat("new session context line\n", 450)
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":    "inkling2-mini",
		"messages": []map[string]any{{"role": "user", "content": newContext}},
	})
	if len(srv.anchorTokens) >= oldAnchorLen || len(srv.anchorTokens) < minAnchorSessionLen {
		t.Fatalf("new session should replace old anchor: new=%d old=%d", len(srv.anchorTokens), oldAnchorLen)
	}

	// Side request followed by Turn 2 of the new session must reuse the new anchor, not re-prefill.
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model":    "inkling2-mini",
		"messages": []map[string]any{{"role": "user", "content": "short title"}},
	})
	mock.stepQueue = []int{tokModelEndSampling}
	_ = postChatCompletion(t, srv, map[string]any{
		"model": "inkling2-mini",
		"messages": []map[string]any{
			{"role": "user", "content": newContext},
			{"role": "assistant", "content": ""},
			{"role": "user", "content": "next question"},
		},
	})
	lastPrefilled := len(mock.prefillCalls[len(mock.prefillCalls)-1])
	if lastPrefilled >= 100 {
		t.Fatalf("expected delta/rewind after side request, got full re-prefill of %d tokens", lastPrefilled)
	}
}
