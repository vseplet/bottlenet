package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/vseplet/bottlenet/internal/tokenizer"
)

func TestExtractContentText(t *testing.T) {
	if got := extractContentText(json.RawMessage(`"hello"`)); got != "hello" {
		t.Fatalf("got %q", got)
	}
	if got := extractContentText(json.RawMessage(`[{"type":"text","text":"a"},{"type":"input_text","text":"b"}]`)); got != "ab" {
		t.Fatalf("got %q", got)
	}
	if got := extractContentText(json.RawMessage(`null`)); got != "" {
		t.Fatalf("got %q", got)
	}
}

func TestParseToolCallPayload(t *testing.T) {
	tc, ok := parseToolCallPayload(`{"name":"read","args":{"path":"API.md"}}`, 0)
	if !ok {
		t.Fatal("expected ok")
	}
	if tc.Function.Name != "read" || tc.Function.Arguments != `{"path":"API.md"}` {
		t.Fatalf("unexpected tool call: %+v", tc)
	}
}

func TestPlanPrefill(t *testing.T) {
	anchor := []int{1, 2, 3, 4}
	cached := []int{1, 2, 3, 4, 9, 9}
	plan, cut := planPrefill(cached, anchor, []int{1, 2, 3, 4, 9, 9, 7})
	if plan != planDelta || cut != len(cached) {
		t.Fatalf("delta: %s %d", plan, cut)
	}
	plan, cut = planPrefill(cached, anchor, []int{1, 2, 3, 4, 8, 7})
	if plan != planRewind || cut != len(anchor) {
		t.Fatalf("rewind: %s %d", plan, cut)
	}
	plan, cut = planPrefill(cached, anchor, []int{5})
	if plan != planResetKeep || cut != 0 {
		t.Fatalf("side: %s %d", plan, cut)
	}
	plan, _ = planPrefill(cached, anchor, []int{5, 6, 7, 8, 9})
	if plan != planResetNew {
		t.Fatalf("reset: %s", plan)
	}
	if !shouldPinAnchor(anchor, []int{1, 2, 3, 4, 5}) {
		t.Fatal("extension should pin")
	}
	if shouldPinAnchor(anchor, []int{9}) {
		t.Fatal("short side request should keep the anchor")
	}
	bigAnchor := make([]int, 35000)
	newSession := make([]int, 10000)
	for i := range bigAnchor {
		bigAnchor[i] = 1
	}
	for i := range newSession {
		newSession[i] = 2
	}
	if plan, _ := planPrefill(bigAnchor, bigAnchor, newSession); plan != planResetNew {
		t.Fatalf("new >=2048 session after larger anchor: got %s, want reset", plan)
	}
	if !shouldPinAnchor(bigAnchor, newSession) {
		t.Fatal("new >=2048 session should pin anchor")
	}
}

func TestToolNameHoldAndRelease(t *testing.T) {
	if !toolNamePrefix("bash") || !toolNamePrefix("web_fetch") {
		t.Fatal("expected tool names to be held")
	}
	if toolNamePrefix("hello world") || toolNamePrefix("123") {
		t.Fatal("prose should not be held")
	}
	tokPath := "../../models/Inkling-2-Mini/tokenizer.json"
	if _, err := os.Stat(tokPath); err != nil {
		t.Skip("tokenizer not present")
	}
	tok, err := tokenizer.LoadTextTokenizer(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	g := newGenAssembler(tok, false)
	name, err := tok.Encode("bash")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range name {
		g.push(id, nil)
	}
	if g.text.Len() != 0 {
		t.Fatalf("tool name leaked into content: %q", g.text.String())
	}
	g.push(tokInvokeToolJSON, nil)
	payload, err := tok.Encode(`{"name":"bash","args":{"cmd":"ls"}}`)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range payload {
		g.push(id, nil)
	}
	g.push(tokEndMessage, nil)
	if len(g.calls) != 1 || g.calls[0].Function.Name != "bash" {
		t.Fatalf("tool call: %+v", g.calls)
	}
	if g.text.Len() != 0 {
		t.Fatalf("content after tool call: %q", g.text.String())
	}

	prose := newGenAssembler(tok, false)
	ids, err := tok.Encode("hello world")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range ids {
		prose.push(id, nil)
	}
	prose.finish(nil)
	if !strings.Contains(prose.text.String(), "hello") {
		t.Fatalf("dropped prose: %q", prose.text.String())
	}
	if resolveFinishReason("length", 1) != "tool_calls" || resolveFinishReason("stop", 0) != "stop" {
		t.Fatal("finish reason")
	}
}

func TestBuildPromptTokensWithTools(t *testing.T) {
	tokPath := "../../models/Inkling-2-Mini/tokenizer.json"
	if _, err := os.Stat(tokPath); err != nil {
		t.Skip("tokenizer not present")
	}
	tok, err := tokenizer.LoadTextTokenizer(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	s := &apiServer{tok: tok, defaultThink: "0"}
	req := &chatCompletionReq{
		ReasoningEffort: "medium",
		Tools: []oaiTool{
			{
				Type: "function",
				Function: oaiToolFunction{
					Name:        "bash",
					Description: "run command",
					Parameters:  map[string]any{"type": "object"},
				},
			},
		},
		Messages: []oaiMessage{
			{Role: "user", Content: json.RawMessage(`"list files"`)},
		},
	}
	ids, err := s.buildPromptTokens(req)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 20 {
		t.Fatalf("prompt too short: %d", len(ids))
	}
	if ids[0] != tokMessageSystem || ids[len(ids)-1] != tokMessageModel {
		t.Fatalf("unexpected boundary tokens: first=%d last=%d", ids[0], ids[len(ids)-1])
	}
}
