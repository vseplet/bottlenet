package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/vseplet/bottlenet/internal/inkling2"
	"github.com/vseplet/bottlenet/internal/tokenizer"
)

const (
	tokMessageUser      = 200000
	tokMessageModel     = 200001
	tokMessageSystem    = 200002
	tokMessageTool      = 200003
	tokContentText      = 200004
	tokModelEndSampling = 200006
	tokContentThinking  = 200008
	tokEndMessage       = 200010
	tokContentXML       = 200024
	tokInvokeToolJSON   = 200049
	tokInvokeToolText   = 200057
)

type chatModel interface {
	Pos() int
	Reset()
	PrefillContext(ctx context.Context, tokens []int, onChunk func(done, total int) error) ([]float32, error)
	Step(token int) ([]float32, error)
	VerifyBatchGPU(tokens []int) ([][]float32, error)
	Snapshot(maxBatch int) inkling2.ModelSnapshot
	Rollback(snap inkling2.ModelSnapshot, acceptLen int)
	CaptureKV() *inkling2.KVCheckpoint
	RestoreKV(cp *inkling2.KVCheckpoint)
}

type apiServer struct {
	mu           sync.Mutex
	m            chatModel
	tok          *tokenizer.TextTokenizer
	eos          int
	defaultThink string
	defaultMaxN  int
	maxCtx       int

	cachedTokens []int
	lastLogits   []float32

	// anchor is the KV at the end of the last pinned prompt, before sampling.
	// The next turn re-encodes the assistant message, so generated ids are not
	// a reliable prefix. Rewinding here keeps the stable prompt and prefills
	// only the new tail. A shorter unrelated request does not replace it.
	anchor       *inkling2.KVCheckpoint
	anchorTokens []int
	anchorLogits []float32

	// checkpointPath, when set, persists the anchor KV (and its tokens) to disk
	// so the first request of a fresh server skips the stable-prompt prefill.
	checkpointPath string
}

type oaiToolFunction struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
}

type oaiTool struct {
	Type     string          `json:"type"`
	Function oaiToolFunction `json:"function"`
}

type oaiToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type oaiToolCall struct {
	Index    int                 `json:"index"`
	ID       string              `json:"id"`
	Type     string              `json:"type"`
	Function oaiToolCallFunction `json:"function"`
}

type oaiMessage struct {
	Role             string          `json:"role"`
	Name             string          `json:"name,omitempty"`
	Content          json.RawMessage `json:"content,omitempty"`
	ReasoningContent string          `json:"reasoning_content,omitempty"`
	ToolCalls        []oaiToolCall   `json:"tool_calls,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

type chatCompletionReq struct {
	Model               string         `json:"model"`
	Messages            []oaiMessage   `json:"messages"`
	Tools               []oaiTool      `json:"tools,omitempty"`
	Stream              bool           `json:"stream"`
	StreamOptions       *streamOptions `json:"stream_options,omitempty"`
	MaxTokens           int            `json:"max_tokens,omitempty"`
	MaxCompletionTokens int            `json:"max_completion_tokens,omitempty"`
	ReasoningEffort     string         `json:"reasoning_effort,omitempty"`
	Temperature         *float64       `json:"temperature,omitempty"`
	TopP                *float64       `json:"top_p,omitempty"`
	RepeatPenalty       *float64       `json:"repeat_penalty,omitempty"`
	PresencePenalty     *float64       `json:"presence_penalty,omitempty"`
}

func runServe(addr string, m *inkling2.Model, tok *tokenizer.TextTokenizer, eos, defaultMaxN, maxCtx int, defaultThink, kvCache string) error {
	s := &apiServer{
		m:              m,
		tok:            tok,
		eos:            eos,
		defaultThink:   defaultThink,
		defaultMaxN:    defaultMaxN,
		maxCtx:         maxCtx,
		checkpointPath: kvCache,
	}
	s.loadCheckpoint()
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)

	fmt.Fprintf(os.Stderr, "OpenAI-compatible server listening on http://%s/v1 (context=%d, think=%s)\n",
		strings.TrimPrefix(addr, ":"), maxCtx, defaultThink)
	return http.ListenAndServe(addr, mux)
}

func (s *apiServer) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	ctxLen := s.maxCtx
	if ctxLen <= 0 {
		ctxLen = 1048576
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data": []map[string]any{
			{
				"id":                 "inkling2-mini",
				"object":             "model",
				"created":            time.Now().Unix(),
				"owned_by":           "bottlenet",
				"context_length":     ctxLen,
				"max_model_len":      ctxLen,
				"max_context_length": ctxLen,
			},
		},
	})
}

func extractContentText(raw json.RawMessage) string {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return ""
	}
	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		return str
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Type == "" || p.Type == "text" || p.Type == "input_text" {
				sb.WriteString(p.Text)
			}
		}
		return sb.String()
	}
	return ""
}

func canonicalSortedJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return "{}"
	}
	return string(b)
}

func (s *apiServer) buildPromptTokens(req *chatCompletionReq) ([]int, error) {
	eff := s.defaultThink
	if strings.TrimSpace(req.ReasoningEffort) != "" {
		eff = parseThinkEffort(req.ReasoningEffort)
	}
	if eff == "" {
		eff = "0"
	}

	var ids []int
	if len(req.Tools) > 0 {
		specs := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			typ := t.Type
			if typ == "" {
				typ = "function"
			}
			params := t.Function.Parameters
			if params == nil {
				params = map[string]any{}
			}
			specs = append(specs, map[string]any{
				"description": t.Function.Description,
				"name":        t.Function.Name,
				"parameters":  params,
				"type":        typ,
			})
		}
		// Go's encoding/json sorts map keys alphabetically and uses compact separators.
		specJSON := canonicalSortedJSON(specs)
		hdr, err := s.tok.Encode("tool_declare")
		if err != nil {
			return nil, err
		}
		body, err := s.tok.Encode(specJSON)
		if err != nil {
			return nil, err
		}
		ids = append(ids, tokMessageSystem)
		ids = append(ids, hdr...)
		ids = append(ids, tokContentXML)
		ids = append(ids, body...)
		ids = append(ids, tokEndMessage)
	}

	effortEmitted := false
	emitEffort := func() error {
		if effortEmitted {
			return nil
		}
		effortEmitted = true
		etoks, err := s.tok.Encode("Thinking effort level: " + eff)
		if err != nil {
			return err
		}
		ids = append(ids, tokMessageSystem, tokContentText)
		ids = append(ids, etoks...)
		ids = append(ids, tokEndMessage)
		return nil
	}

	toolNameByID := map[string]string{}
	for _, msg := range req.Messages {
		if msg.Role != "system" {
			if err := emitEffort(); err != nil {
				return nil, err
			}
		}
		var roleTok int
		switch msg.Role {
		case "system":
			roleTok = tokMessageSystem
		case "user":
			roleTok = tokMessageUser
		case "assistant":
			roleTok = tokMessageModel
		case "tool":
			roleTok = tokMessageTool
		default:
			return nil, fmt.Errorf("unsupported role %q", msg.Role)
		}

		var nameToks []int
		if msg.Role == "tool" {
			name := msg.Name
			if name == "" && msg.ToolCallID != "" {
				name = toolNameByID[msg.ToolCallID]
			}
			if name != "" {
				var err error
				if nameToks, err = s.tok.Encode(name); err != nil {
					return nil, err
				}
			}
		} else if msg.Role == "assistant" && msg.Name != "" {
			var err error
			if nameToks, err = s.tok.Encode(msg.Name); err != nil {
				return nil, err
			}
		}

		if msg.Role == "assistant" && msg.ReasoningContent != "" {
			rtoks, err := s.tok.Encode(msg.ReasoningContent)
			if err != nil {
				return nil, err
			}
			ids = append(ids, roleTok)
			ids = append(ids, nameToks...)
			ids = append(ids, tokContentThinking)
			ids = append(ids, rtoks...)
			ids = append(ids, tokEndMessage)
		}

		content := extractContentText(msg.Content)
		if content != "" || (msg.Role != "assistant" || (len(msg.ToolCalls) == 0 && msg.ReasoningContent == "")) {
			ctoks, err := s.tok.Encode(content)
			if err != nil {
				return nil, err
			}
			ids = append(ids, roleTok)
			ids = append(ids, nameToks...)
			ids = append(ids, tokContentText)
			ids = append(ids, ctoks...)
			ids = append(ids, tokEndMessage)
		}

		if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
			for _, tc := range msg.ToolCalls {
				if tc.ID != "" {
					toolNameByID[tc.ID] = tc.Function.Name
				}
				var argsObj map[string]any
				if strings.TrimSpace(tc.Function.Arguments) != "" {
					if err := json.Unmarshal([]byte(tc.Function.Arguments), &argsObj); err != nil {
						argsObj = map[string]any{}
					}
				}
				if argsObj == nil {
					argsObj = map[string]any{}
				}
				keys := make([]string, 0, len(argsObj))
				for k := range argsObj {
					keys = append(keys, k)
				}
				sort.Strings(keys)
				var argBuf bytes.Buffer
				argBuf.WriteByte('{')
				for i, k := range keys {
					if i > 0 {
						argBuf.WriteByte(',')
					}
					kb, _ := json.Marshal(k)
					vb, _ := json.Marshal(argsObj[k])
					argBuf.Write(kb)
					argBuf.WriteByte(':')
					argBuf.Write(vb)
				}
				argBuf.WriteByte('}')
				nameB, _ := json.Marshal(tc.Function.Name)
				payload := fmt.Sprintf(`{"name":%s,"args":%s}`, string(nameB), argBuf.String())

				fnToks, err := s.tok.Encode(tc.Function.Name)
				if err != nil {
					return nil, err
				}
				payToks, err := s.tok.Encode(payload)
				if err != nil {
					return nil, err
				}
				ids = append(ids, tokMessageModel)
				ids = append(ids, fnToks...)
				ids = append(ids, tokInvokeToolJSON)
				ids = append(ids, payToks...)
				ids = append(ids, tokEndMessage)
			}
		}
		if msg.Role == "assistant" {
			ids = append(ids, tokModelEndSampling)
		}
	}
	if err := emitEffort(); err != nil {
		return nil, err
	}

	// Start assistant generation.
	if eff != "0" || len(req.Tools) > 0 {
		ids = append(ids, tokMessageModel)
	} else {
		ids = append(ids, tokMessageModel, tokContentText)
	}
	return ids, nil
}

type prefillPlan int

const (
	planDelta prefillPlan = iota
	planRewind
	planResetKeep
	planResetNew
)

func (p prefillPlan) String() string {
	switch p {
	case planDelta:
		return "delta"
	case planRewind:
		return "rewind"
	case planResetKeep:
		return "side"
	default:
		return "reset"
	}
}

func hasTokenPrefix(s, prefix []int) bool {
	if len(prefix) == 0 || len(s) < len(prefix) {
		return false
	}
	for i, v := range prefix {
		if s[i] != v {
			return false
		}
	}
	return true
}

const minAnchorSessionLen = 2048

// planPrefill chooses how to reuse KV. cut is the number of prompt tokens
// already represented by the state that plan selects.
func planPrefill(cached, anchor, prompt []int) (prefillPlan, int) {
	cachedOK := hasTokenPrefix(prompt, cached)
	anchorOK := hasTokenPrefix(prompt, anchor)
	if cachedOK && (!anchorOK || len(cached) >= len(anchor)) {
		return planDelta, len(cached)
	}
	if anchorOK {
		return planRewind, len(anchor)
	}
	if len(anchor) > 0 && len(prompt) < len(anchor) && len(prompt) < minAnchorSessionLen {
		return planResetKeep, 0
	}
	return planResetNew, 0
}

func shouldPinAnchor(anchor, prompt []int) bool {
	if len(anchor) == 0 {
		return true
	}
	if hasTokenPrefix(prompt, anchor) {
		return true
	}
	return len(prompt) >= len(anchor) || len(prompt) >= minAnchorSessionLen
}

func (s *apiServer) pinAnchor(prompt []int, logits []float32) {
	s.anchor = s.m.CaptureKV()
	s.anchorTokens = append([]int(nil), prompt...)
	s.anchorLogits = append([]float32(nil), logits...)
	s.saveCheckpoint()
}

func (s *apiServer) saveCheckpoint() {
	if s.checkpointPath == "" || s.anchor == nil {
		return
	}
	if err := s.anchor.Save(s.checkpointPath); err != nil {
		fmt.Fprintf(os.Stderr, "kv checkpoint save: %v\n", err)
		return
	}
	tokJSON, err := json.Marshal(s.anchorTokens)
	if err != nil {
		return
	}
	if err := os.WriteFile(s.checkpointPath+".tokens", tokJSON, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "kv checkpoint tokens save: %v\n", err)
		return
	}
	logitJSON, err := json.Marshal(s.anchorLogits)
	if err != nil {
		return
	}
	if err := os.WriteFile(s.checkpointPath+".logits", logitJSON, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "kv checkpoint logits save: %v\n", err)
		return
	}
	fmt.Fprintf(os.Stderr, "kv checkpoint saved: %d tokens\n", len(s.anchorTokens))
}

func (s *apiServer) loadCheckpoint() {
	if s.checkpointPath == "" {
		return
	}
	cp, err := inkling2.LoadKVCheckpoint(s.checkpointPath)
	if err != nil {
		return
	}
	tokJSON, err := os.ReadFile(s.checkpointPath + ".tokens")
	if err != nil {
		return
	}
	var toks []int
	if err := json.Unmarshal(tokJSON, &toks); err != nil {
		return
	}
	logitJSON, err := os.ReadFile(s.checkpointPath + ".logits")
	if err != nil {
		return
	}
	var logits []float32
	if err := json.Unmarshal(logitJSON, &logits); err != nil {
		return
	}
	s.m.RestoreKV(cp)
	s.anchor = cp
	s.anchorTokens = append([]int(nil), toks...)
	s.anchorLogits = append([]float32(nil), logits...)
	s.cachedTokens = append([]int(nil), toks...)
	s.lastLogits = append([]float32(nil), logits...)
	fmt.Fprintf(os.Stderr, "kv checkpoint loaded: %d tokens\n", len(toks))
}

func (s *apiServer) recoverAfterPrefillError() {
	if s.anchor != nil {
		s.m.RestoreKV(s.anchor)
		s.cachedTokens = append([]int(nil), s.anchorTokens...)
		s.lastLogits = append([]float32(nil), s.anchorLogits...)
		return
	}
	s.m.Reset()
	s.cachedTokens = nil
	s.lastLogits = nil
}

func (s *apiServer) prefillPrompt(ctx context.Context, prompt []int, tick func(done, total int) error) ([]float32, error) {
	if s.maxCtx > 0 && len(prompt) >= s.maxCtx {
		return nil, fmt.Errorf("prompt length %d exceeds context limit %d", len(prompt), s.maxCtx)
	}
	plan, cut := planPrefill(s.cachedTokens, s.anchorTokens, prompt)
	fmt.Fprintf(os.Stderr, "prefill plan=%s prompt=%d reuse=%d new=%d\n", plan, len(prompt), cut, len(prompt)-cut)

	var logits []float32
	var err error
	switch plan {
	case planDelta:
		if cut == len(prompt) && len(s.lastLogits) > 0 {
			return s.lastLogits, nil
		}
		logits, err = s.m.PrefillContext(ctx, prompt[cut:], tick)
	case planRewind:
		s.m.RestoreKV(s.anchor)
		s.cachedTokens = append([]int(nil), s.anchorTokens...)
		if cut == len(prompt) {
			if len(s.anchorLogits) == 0 {
				err = fmt.Errorf("missing cached logits")
				break
			}
			s.lastLogits = s.anchorLogits
			return s.anchorLogits, nil
		}
		logits, err = s.m.PrefillContext(ctx, prompt[cut:], tick)
	default:
		s.m.Reset()
		s.cachedTokens = nil
		s.lastLogits = nil
		logits, err = s.m.PrefillContext(ctx, prompt, tick)
	}
	if err != nil {
		s.recoverAfterPrefillError()
		return nil, err
	}
	s.cachedTokens = append([]int(nil), prompt...)
	s.lastLogits = logits
	if plan != planResetKeep && shouldPinAnchor(s.anchorTokens, prompt) {
		s.pinAnchor(prompt, logits)
	}
	return logits, nil
}

type genMode int

const (
	modeHeader genMode = iota
	modeThinking
	modeText
	modeToolJSON
)

func parseToolCallPayload(raw string, idx int) (oaiToolCall, bool) {
	var parsed struct {
		Name string         `json:"name"`
		Args map[string]any `json:"args"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &parsed); err != nil || parsed.Name == "" {
		return oaiToolCall{}, false
	}
	argsBytes, err := json.Marshal(parsed.Args)
	if err != nil || parsed.Args == nil {
		argsBytes = []byte("{}")
	}
	return oaiToolCall{
		Index: idx,
		ID:    fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), idx),
		Type:  "function",
		Function: oaiToolCallFunction{
			Name:      parsed.Name,
			Arguments: string(argsBytes),
		},
	}, true
}

// toolNamePrefix reports whether s can still be the start of a tool name.
// Header bytes that fail this are ordinary text and must be streamed.
func toolNamePrefix(s string) bool {
	if s == "" || len(s) > 64 {
		return s == ""
	}
	for i, r := range s {
		ok := r == '_' || r == '.' || r == ':' || r == '/' || r == '-' ||
			(r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
		if i == 0 {
			ok = r == '_' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
		}
		if !ok {
			return false
		}
	}
	return true
}

func resolveFinishReason(reason string, calls int) string {
	if calls > 0 && (reason == "stop" || reason == "length") {
		return "tool_calls"
	}
	return reason
}

// genAssembler turns sampled ids into text, reasoning, and tool calls.
// Bytes before a content marker are held only while they still look like a
// tool name; anything else is emitted as content instead of being dropped.
type genAssembler struct {
	tok      *tokenizer.TextTokenizer
	mode     genMode
	dec      *tokenizer.TextDecoder
	header   strings.Builder
	think    strings.Builder
	text     strings.Builder
	toolJSON strings.Builder
	calls    []oaiToolCall
}

func newGenAssembler(tok *tokenizer.TextTokenizer, startInText bool) *genAssembler {
	mode := modeHeader
	if startInText {
		mode = modeText
	}
	return &genAssembler{
		tok:  tok,
		mode: mode,
		dec:  &tokenizer.TextDecoder{Tokenizer: tok},
	}
}

func (g *genAssembler) newDec() *tokenizer.TextDecoder {
	return &tokenizer.TextDecoder{Tokenizer: g.tok}
}

func (g *genAssembler) emit(delta map[string]any, emit func(map[string]any)) {
	if emit != nil && len(delta) > 0 {
		emit(delta)
	}
}

func (g *genAssembler) promoteHeader(emit func(map[string]any)) {
	if g.header.Len() == 0 {
		g.mode = modeText
		return
	}
	s := g.header.String()
	g.header.Reset()
	g.text.WriteString(s)
	g.mode = modeText
	g.emit(map[string]any{"content": s}, emit)
}

func (g *genAssembler) flushHeader(emit func(map[string]any)) {
	if rest := g.dec.Flush(); rest != "" {
		g.header.WriteString(rest)
	}
	if g.header.Len() == 0 {
		return
	}
	s := g.header.String()
	g.header.Reset()
	g.text.WriteString(s)
	g.emit(map[string]any{"content": s}, emit)
}

func (g *genAssembler) flushDec(buf *strings.Builder, field string, emit func(map[string]any)) {
	rest := g.dec.Flush()
	if rest == "" {
		return
	}
	buf.WriteString(rest)
	g.emit(map[string]any{field: rest}, emit)
}

func (g *genAssembler) takeTool(emit func(map[string]any)) {
	if rest := g.dec.Flush(); rest != "" {
		g.toolJSON.WriteString(rest)
	}
	raw := g.toolJSON.String()
	g.toolJSON.Reset()
	if strings.TrimSpace(raw) == "" {
		return
	}
	tc, ok := parseToolCallPayload(raw, len(g.calls))
	if !ok {
		return
	}
	g.calls = append(g.calls, tc)
	g.emit(map[string]any{"tool_calls": []oaiToolCall{tc}}, emit)
}

func (g *genAssembler) flushOpen(emit func(map[string]any)) {
	switch g.mode {
	case modeHeader:
		g.flushHeader(emit)
	case modeThinking:
		g.flushDec(&g.think, "reasoning_content", emit)
	case modeText:
		g.flushDec(&g.text, "content", emit)
	case modeToolJSON:
		g.takeTool(emit)
	}
}

func (g *genAssembler) push(id int, emit func(map[string]any)) {
	switch id {
	case tokMessageModel:
		g.flushOpen(emit)
		g.dec = g.newDec()
		g.header.Reset()
		g.mode = modeHeader
	case tokContentThinking:
		if g.mode == modeHeader {
			g.flushHeader(emit)
		} else {
			g.flushOpen(emit)
		}
		g.dec = g.newDec()
		g.mode = modeThinking
	case tokContentText:
		if g.mode == modeHeader {
			g.flushHeader(emit)
		} else {
			g.flushOpen(emit)
		}
		g.dec = g.newDec()
		g.mode = modeText
	case tokInvokeToolJSON, tokInvokeToolText:
		if g.mode != modeHeader {
			g.flushOpen(emit)
		}
		g.dec = g.newDec()
		g.header.Reset()
		g.toolJSON.Reset()
		g.mode = modeToolJSON
	case tokEndMessage:
		g.flushOpen(emit)
		g.dec = g.newDec()
		g.header.Reset()
		g.mode = modeHeader
	default:
		g.pushPlain(id, emit)
	}
}

func (g *genAssembler) pushPlain(id int, emit func(map[string]any)) {
	piece := g.dec.Push(id)
	switch g.mode {
	case modeHeader:
		if piece != "" {
			g.header.WriteString(piece)
		}
		if !toolNamePrefix(g.header.String()) {
			g.promoteHeader(emit)
		}
	case modeThinking:
		if piece != "" {
			g.think.WriteString(piece)
			g.emit(map[string]any{"reasoning_content": piece}, emit)
		}
	case modeText:
		if piece != "" {
			g.text.WriteString(piece)
			g.emit(map[string]any{"content": piece}, emit)
		}
	case modeToolJSON:
		if piece != "" {
			g.toolJSON.WriteString(piece)
		}
	}
}

func (g *genAssembler) finish(emit func(map[string]any)) {
	g.flushOpen(emit)
}

func (s *apiServer) lock(ctx context.Context, ping func()) (func(), error) {
	for {
		if s.mu.TryLock() {
			return s.mu.Unlock, nil
		}
		if ping != nil {
			ping()
		}
		timer := time.NewTimer(time.Second)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}

func writeStreamError(w http.ResponseWriter, flusher http.Flusher, msg string) {
	b, _ := json.Marshal(map[string]any{
		"error": map[string]any{"message": msg, "type": "server_error"},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *apiServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req chatCompletionReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid JSON: "+err.Error(), http.StatusBadRequest)
		return
	}

	var flusher http.Flusher
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		flusher, _ = w.(http.Flusher)
		_, _ = fmt.Fprintf(w, ": open\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}

	unlock, lockErr := s.lock(r.Context(), func() {
		if !req.Stream || flusher == nil {
			return
		}
		_, _ = fmt.Fprintf(w, ": queued\n\n")
		flusher.Flush()
	})
	if lockErr != nil {
		if req.Stream {
			writeStreamError(w, flusher, lockErr.Error())
			return
		}
		http.Error(w, lockErr.Error(), http.StatusRequestTimeout)
		return
	}
	defer unlock()

	fail := func(err error) {
		if req.Stream {
			writeStreamError(w, flusher, err.Error())
			return
		}
		http.Error(w, err.Error(), http.StatusBadRequest)
	}

	promptTokens, err := s.buildPromptTokens(&req)
	if err != nil {
		fail(err)
		return
	}
	var lastPing time.Time
	logits, err := s.prefillPrompt(r.Context(), promptTokens, func(done, total int) error {
		if err := r.Context().Err(); err != nil {
			return err
		}
		if !req.Stream || flusher == nil || time.Since(lastPing) < time.Second {
			return nil
		}
		lastPing = time.Now()
		_, _ = fmt.Fprintf(w, ": prefill %d/%d\n\n", done, total)
		flusher.Flush()
		return nil
	})
	if err != nil {
		fail(err)
		return
	}

	maxGen := s.defaultMaxN
	if req.MaxCompletionTokens > 0 {
		maxGen = req.MaxCompletionTokens
	} else if req.MaxTokens > 0 {
		maxGen = req.MaxTokens
	}
	if maxGen <= 0 {
		maxGen = 8192
	}

	respID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()
	modelName := req.Model
	if modelName == "" {
		modelName = "inkling2-mini"
	}

	emitSSE := func(delta map[string]any, finishReason any) {
		if !req.Stream {
			return
		}
		chunk := map[string]any{
			"id":      respID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   modelName,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		b, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}

	if req.Stream {
		emitSSE(map[string]any{"role": "assistant"}, nil)
	}

	g := newGenAssembler(s.tok, len(promptTokens) > 0 && promptTokens[len(promptTokens)-1] == tokContentText)
	genCount := 0
	finishReason := "length"
	emitDelta := func(delta map[string]any) { emitSSE(delta, nil) }
	genStart := time.Now()
	var genLogged time.Time
	var specSteps, specDrafted, specAccepted int
	repeatPenalty := 1.08
	if req.RepeatPenalty != nil {
		repeatPenalty = *req.RepeatPenalty
	}
	presencePenalty := 0.0
	if req.PresencePenalty != nil {
		presencePenalty = *req.PresencePenalty
	}
	temp := 0.6
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	topP := 0.95
	if req.TopP != nil {
		topP = *req.TopP
	}
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	var logitsBuf []float32
	genStartPos := len(s.cachedTokens)
	recentWindow := func() []int {
		if genCount <= 0 || len(s.cachedTokens) <= genStartPos {
			return nil
		}
		start := len(s.cachedTokens) - 128
		if start < genStartPos {
			start = genStartPos
		}
		return s.cachedTokens[start:]
	}
	pickToken := func(lg []float32, extraRecent []int) int {
		return sampleToken(lg, recentWindow(), extraRecent, repeatPenalty, presencePenalty, temp, topP, rng, &logitsBuf)
	}
	fmt.Fprintf(os.Stderr, "gen start  ctx %d/%d  max %d tok  temp=%.2f rp=%.2f\n", s.m.Pos(), s.maxCtx, maxGen, temp, repeatPenalty)

	for genCount < maxGen {
		if r.Context().Err() != nil {
			break
		}
		if s.maxCtx > 0 && s.m.Pos() >= s.maxCtx {
			finishReason = "length"
			break
		}
		next := pickToken(logits, nil)

		if next == s.eos || next == tokModelEndSampling {
			genCount++
			// Consume closing <|content_model_end_sampling|> into KV cache.
			if nextLogits, stepErr := s.m.Step(tokModelEndSampling); stepErr == nil {
				s.cachedTokens = append(s.cachedTokens, tokModelEndSampling)
				s.lastLogits = nextLogits
			}
			finishReason = "stop"
			break
		}

		draft := promptLookupDraft(s.cachedTokens, next, 4, 3, 4, s.eos, tokModelEndSampling)
		if len(draft) >= 2 {
			rem := maxGen - genCount - 1
			if s.maxCtx > 0 && s.maxCtx-s.m.Pos()-1 < rem {
				rem = s.maxCtx - s.m.Pos() - 1
			}
			if rem < len(draft) {
				if rem < 2 {
					draft = nil
				} else {
					draft = draft[:rem]
				}
			}
		}

		if len(draft) >= 2 {
			verifyToks := make([]int, 1+len(draft))
			verifyToks[0] = next
			copy(verifyToks[1:], draft)
			snap := s.m.Snapshot(len(verifyToks))
			logitsAll, verifyErr := s.m.VerifyBatchGPU(verifyToks)
			if verifyErr != nil {
				break
			}
			genCount++
			s.cachedTokens = append(s.cachedTokens, next)
			g.push(next, emitDelta)
			acceptLen := 1
			nextLogits := logitsAll[0]
			for j := 0; j < len(draft); j++ {
				if pickToken(logitsAll[j], draft[:j]) != draft[j] {
					break
				}
				acceptLen++
				genCount++
				s.cachedTokens = append(s.cachedTokens, draft[j])
				g.push(draft[j], emitDelta)
				nextLogits = logitsAll[j+1]
			}
			if acceptLen < len(verifyToks) {
				s.m.Rollback(snap, acceptLen)
			}
			specSteps++
			specDrafted += len(draft)
			specAccepted += acceptLen - 1
			s.lastLogits = nextLogits
			logits = nextLogits
			logGen(genCount, s.m.Pos(), s.maxCtx, genStart, &genLogged)
			continue
		}

		genCount++
		nextLogits, stepErr := s.m.Step(next)
		if stepErr != nil {
			break
		}
		s.cachedTokens = append(s.cachedTokens, next)
		s.lastLogits = nextLogits
		logits = nextLogits
		logGen(genCount, s.m.Pos(), s.maxCtx, genStart, &genLogged)
		g.push(next, emitDelta)
	}
	if specSteps > 0 {
		fmt.Fprintf(os.Stderr, "gen spec   steps %d  accepted %d/%d (%.0f%%)\n",
			specSteps, specAccepted, specDrafted, 100*float64(specAccepted)/float64(specDrafted))
	}
	g.finish(emitDelta)
	finishReason = resolveFinishReason(finishReason, len(g.calls))

	if req.Stream {
		emitSSE(map[string]any{}, finishReason)
		usageChunk := map[string]any{
			"id":      respID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   modelName,
			"choices": []any{},
			"usage": map[string]any{
				"prompt_tokens":     len(promptTokens),
				"completion_tokens": genCount,
				"total_tokens":      len(promptTokens) + genCount,
			},
		}
		ub, _ := json.Marshal(usageChunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", ub)
		_, _ = fmt.Fprintf(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	msg := map[string]any{
		"role":    "assistant",
		"content": g.text.String(),
	}
	if g.think.Len() > 0 {
		msg["reasoning_content"] = g.think.String()
	}
	if len(g.calls) > 0 {
		msg["tool_calls"] = g.calls
		if g.text.Len() == 0 {
			msg["content"] = nil
		}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"id":      respID,
		"object":  "chat.completion",
		"created": created,
		"model":   modelName,
		"choices": []map[string]any{
			{
				"index":         0,
				"message":       msg,
				"finish_reason": finishReason,
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     len(promptTokens),
			"completion_tokens": genCount,
			"total_tokens":      len(promptTokens) + genCount,
		},
	})
}

func sampleToken(logits []float32, recent, extraRecent []int, repeatPenalty, presencePenalty, temp, topP float64, rng *rand.Rand, buf *[]float32) int {
	if len(logits) == 0 {
		return 0
	}
	hasPenalty := (repeatPenalty > 1.0 || presencePenalty != 0.0) && (len(recent) > 0 || len(extraRecent) > 0)
	if !hasPenalty && temp <= 0 {
		return argmax(logits)
	}
	if cap(*buf) < len(logits) {
		*buf = make([]float32, len(logits))
	} else {
		*buf = (*buf)[:len(logits)]
	}
	work := *buf
	copy(work, logits)

	if hasPenalty {
		rp := float32(repeatPenalty)
		pp := float32(presencePenalty)
		var seen [160]int
		nSeen := 0
		addList := func(ids []int) {
			for _, id := range ids {
				dup := false
				for k := 0; k < nSeen; k++ {
					if seen[k] == id {
						dup = true
						break
					}
				}
				if !dup && nSeen < len(seen) {
					seen[nSeen] = id
					nSeen++
				}
			}
		}
		addList(recent)
		addList(extraRecent)
		for _, id := range seen[:nSeen] {
			if id < 0 || id >= len(work) {
				continue
			}
			v := work[id]
			if rp > 1.0 {
				if v > 0 {
					v /= rp
				} else {
					v *= rp
				}
			}
			if pp != 0.0 {
				v -= pp
			}
			work[id] = v
		}
	}

	if temp <= 0 {
		return argmax(work)
	}

	type cand struct {
		id int
		v  float32
	}
	const topK = 64
	var top [topK]cand
	nTop := 0
	minIdx := 0
	for i, v := range work {
		if nTop < topK {
			top[nTop] = cand{i, v}
			if v < top[minIdx].v {
				minIdx = nTop
			}
			nTop++
		} else if v > top[minIdx].v {
			top[minIdx] = cand{i, v}
			minIdx = 0
			for k := 1; k < topK; k++ {
				if top[k].v < top[minIdx].v {
					minIdx = k
				}
			}
		}
	}
	sort.Slice(top[:nTop], func(i, j int) bool { return top[i].v > top[j].v })
	invT := 1.0 / temp
	maxV := float64(top[0].v)
	probs := make([]float64, nTop)
	sum := 0.0
	for i := 0; i < nTop; i++ {
		p := math.Exp((float64(top[i].v) - maxV) * invT)
		probs[i] = p
		sum += p
	}
	if sum <= 0 {
		return top[0].id
	}
	cutoff := nTop
	if topP > 0 && topP < 1.0 {
		cum := 0.0
		for i := 0; i < nTop; i++ {
			probs[i] /= sum
			cum += probs[i]
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
		sum = cum
	} else {
		for i := 0; i < nTop; i++ {
			probs[i] /= sum
		}
		sum = 1.0
	}
	r := rng.Float64() * sum
	acc := 0.0
	for i := 0; i < cutoff; i++ {
		acc += probs[i]
		if r <= acc {
			return top[i].id
		}
	}
	return top[0].id
}
