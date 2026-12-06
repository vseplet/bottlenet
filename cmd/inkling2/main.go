package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/vseplet/bottlenet/internal/chatui"
	"github.com/vseplet/bottlenet/internal/inkling2"
	"github.com/vseplet/bottlenet/internal/safetensors"
	"github.com/vseplet/bottlenet/internal/tokenizer"
)

func main() {
	if _, set := os.LookupEnv("GOGC"); !set {
		debug.SetGCPercent(200)
	}
	dir := flag.String("model", "models/Inkling-2-Mini", "model directory")
	budgetGiB := flag.Float64("budget-gib", 9.5, "pinned weights RAM budget in GiB (leaves room for KV + Go runtime within 10-15 GB)")
	maxGen := flag.Int("n", 8192, "max tokens to generate per turn")
	maxCtx := flag.Int("context", 200000, "max context length in tokens (0 = model max)")
	topK := flag.Int("top-k", 0, "override active experts per token (0 = config default, e.g. 4 or 6 for speed)")
	useMTP := flag.Bool("mtp", false, "enable mtp.safetensors speculative decoding")
	mtpDrafts := flag.Int("mtp-k", 4, "number of draft tokens per MTP verify round (1..7)")
	think := flag.String("think", "0", "thinking effort in chat: 0/none, minimal (0.1), low (0.2), medium (0.7), high (0.9), max (0.99)")
	prompt := flag.String("prompt", "", "single non-interactive prompt")
	tokensFlag := flag.String("tokens", "", "comma-separated token IDs")
	chat := flag.Bool("chat", false, "interactive TUI chat")
	serveAddr := flag.String("serve", "", "start OpenAI-compatible HTTP server on address (e.g. :8080)")
	kvCache := flag.String("kv-cache", "", "persist the prompt-prefix KV checkpoint to this file (skips first-request prefill on restart)")
	flag.Parse()

	var c *inkling2.Config
	var err error
	var store interface {
		safetensors.Store
		Close() error
	}
	tokPath := filepath.Join(*dir, "tokenizer.json")
	if strings.HasSuffix(strings.ToLower(*dir), ".gguf") {
		gs, gerr := inkling2.OpenGGUF(*dir)
		if gerr != nil {
			fatal(gerr)
		}
		store = gs
		c = gs.Config()
		if _, stErr := os.Stat(tokPath); stErr != nil {
			altTok := filepath.Join(filepath.Dir(*dir), "tokenizer.json")
			if _, stErr2 := os.Stat(altTok); stErr2 == nil {
				tokPath = altTok
			} else {
				tokPath = "models/Inkling-2-Mini/tokenizer.json"
			}
		}
	} else {
		c, err = inkling2.LoadConfig(filepath.Join(*dir, "config.json"))
		if err != nil {
			fatal(err)
		}
		idxPath := filepath.Join(*dir, "model.safetensors.index.json")
		if _, statErr := os.Stat(idxPath); statErr == nil {
			store, err = safetensors.OpenIndex(idxPath)
		} else {
			store, err = safetensors.Open(filepath.Join(*dir, "model.safetensors"))
		}
		if err != nil {
			fatal(err)
		}
	}
	defer store.Close()

	if *topK > 0 {
		if *topK > c.Text.Experts {
			fatal(fmt.Errorf("top-k %d exceeds total experts %d", *topK, c.Text.Experts))
		}
		c.Text.ActiveExperts = *topK
	}

	tok, err := tokenizer.LoadTextTokenizer(tokPath)
	if err != nil {
		fatal(err)
	}

	m, err := inkling2.OpenModel(store, c)
	if err != nil {
		fatal(err)
	}
	budget := int64(*budgetGiB * float64(1<<30))
	if err := m.ConfigureMemory(budget); err != nil {
		fatal(err)
	}
	fmt.Fprintf(os.Stderr, "Inkling-2-Mini loaded: pinned %.2f GiB (budget %.2f GiB), streaming outer layers with F_NOCACHE\n",
		float64(m.PinnedBytes())/float64(1<<30), *budgetGiB)
	if !*chat {
		m.SetLog(func(s string) { fmt.Fprintln(os.Stderr, s) })
	}

	if *serveAddr != "" {
		if err := runServe(*serveAddr, m, tok, c.EOSTokenID, *maxGen, *maxCtx, parseThinkEffort(*think), *kvCache); err != nil {
			fatal(err)
		}
		return
	}
	if *chat {
		b := &chatBackend{m: m, tok: tok, eos: c.EOSTokenID, maxGen: *maxGen, maxCtx: *maxCtx, think: parseThinkEffort(*think)}
		if err := chatui.Run(b, fmt.Sprintf("Inkling-2-Mini · ctx %d · %.1f GiB pinned", *maxCtx, *budgetGiB)); err != nil {
			fatal(err)
		}
		return
	}
	var ids []int
	if *tokensFlag != "" {
		for _, s := range strings.Split(*tokensFlag, ",") {
			id, convErr := strconv.Atoi(strings.TrimSpace(s))
			if convErr != nil {
				fatal(convErr)
			}
			ids = append(ids, id)
		}
	} else {
		text := *prompt
		if text == "" {
			text = "Hello!"
		}
		ids, err = tok.Encode(text)
		if err != nil {
			fatal(err)
		}
	}
	var mtp *inkling2.MTPModel
	if *useMTP {
		mtpPath := filepath.Join(*dir, "mtp.safetensors")
		if mtp, err = inkling2.OpenMTP(mtpPath, m); err != nil {
			fatal(err)
		}
		fmt.Fprintf(os.Stderr, "MTP drafter loaded from %s (block_k=%d)\n", mtpPath, *mtpDrafts)
	}

	t0 := time.Now()
	var logits []float32
	var lastTargets [4][]float32
	if mtp != nil && len(ids) > 1 {
		// Prefill in chunks of 8 so VerifyBatch captures targets for MTP context KV.
		for st := 0; st < len(ids); st += 8 {
			en := st + 8
			if en > len(ids) {
				en = len(ids)
			}
			fmt.Fprintf(os.Stderr, "prefill %d/%d  mtp verify %d tok\n", st, len(ids), en-st)
			lAll, tAll, vErr := m.VerifyBatch(ids[st:en])
			if vErr != nil {
				fatal(vErr)
			}
			for b := range tAll {
				if err := mtp.WriteContextKV(tAll[b], st+b); err != nil {
					fatal(err)
				}
			}
			logits = lAll[len(lAll)-1]
			lastTargets = tAll[len(tAll)-1]
		}
	} else {
		if logits, err = m.Prefill(ids); err != nil {
			fatal(err)
		}
	}
	prefillDur := time.Since(t0)
	m.Prof = inkling2.Profile{}
	t1 := time.Now()
	fmt.Fprintf(os.Stderr, "gen start  ctx %d/%d  max %d tok\n", m.Pos(), *maxCtx, *maxGen)
	var genLogged time.Time
	dec := &tokenizer.TextDecoder{Tokenizer: tok}
	genCount := 0
	if mtp != nil {
		anchor := ids[len(ids)-1]
		anchorPos := len(ids) - 1
		nextTok := argmax(logits)
		if nextTok != c.EOSTokenID && nextTok != 200010 {
			fmt.Print(dec.Push(nextTok))
			genCount++
			kDraft := *mtpDrafts
			if kDraft < 1 {
				kDraft = 1
			} else if kDraft > 6 {
				kDraft = 6
			}
			rounds, totalAccepted := 0, 0
			for genCount < *maxGen {
				draft, dErr := mtp.DraftBlock(anchor, anchorPos, lastTargets)
				if dErr != nil {
					fatal(dErr)
				}
				// draft[0] corresponds to nextTok (pos = anchorPos+1); draft[1..kDraft] are the speculative tokens after nextTok.
				endK := 1 + kDraft
				if endK > len(draft) {
					endK = len(draft)
				}
				spec := draft[1:endK]
				vToks := make([]int, 1+len(spec))
				vToks[0] = nextTok
				copy(vToks[1:], spec)
				snap := m.Snapshot(len(vToks))
				lAll, tAll, vErr := m.VerifyBatch(vToks)
				if vErr != nil {
					fatal(vErr)
				}
				rounds++
				acceptLen := 1 // nextTok is always verified at snap.Pos()+0
				nextAnchor := argmax(lAll[0])
				for k := 0; k < len(spec); k++ {
					if nextAnchor != spec[k] {
						break
					}
					acceptLen++
					if genCount+acceptLen-1 >= *maxGen {
						nextAnchor = c.EOSTokenID
						break
					}
					nextAnchor = argmax(lAll[k+1])
				}
				m.Rollback(snap, acceptLen)
				for j := 0; j < acceptLen; j++ {
					if err := mtp.WriteContextKV(tAll[j], snap.Pos()+j); err != nil {
						fatal(err)
					}
					if j > 0 {
						fmt.Print(dec.Push(spec[j-1]))
						genCount++
						totalAccepted++
					}
				}
				anchor = vToks[acceptLen-1]
				anchorPos = snap.Pos() + acceptLen - 1
				lastTargets = tAll[acceptLen-1]
				if nextAnchor == c.EOSTokenID || nextAnchor == 200010 || genCount >= *maxGen {
					break
				}
				fmt.Print(dec.Push(nextAnchor))
				genCount++
				nextTok = nextAnchor
				logGen(genCount, m.Pos(), *maxCtx, t1, &genLogged)
			}
			fmt.Fprintf(os.Stderr, "\n[MTP rounds=%d extra_accepted=%d avg_tok_per_round=%.2f]\n",
				rounds, totalAccepted, float64(genCount-1)/maxFloat(float64(rounds), 1))
		}
	} else {
		for i := 0; i < *maxGen; i++ {
			next := argmax(logits)
			if next == c.EOSTokenID || next == 200010 {
				break
			}
			fmt.Print(dec.Push(next))
			genCount++
			logits, err = m.Step(next)
			if err != nil {
				fatal(err)
			}
			logGen(genCount, m.Pos(), *maxCtx, t1, &genLogged)
		}
	}
	fmt.Print(dec.Flush())
	fmt.Println()
	decodeDur := time.Since(t1)
	fmt.Fprintf(os.Stderr, "prefill %d tok in %v | decode %d tok in %v (%.2f tok/s)\n",
		len(ids), prefillDur.Round(time.Millisecond), genCount, decodeDur.Round(time.Millisecond),
		float64(genCount)/maxFloat(decodeDur.Seconds(), 1e-6))
	p := m.Prof
	if p.Tokens > 0 {
		hitPct := 0.0
		if p.OuterTotal > 0 {
			hitPct = 100.0 * float64(p.OuterHits) / float64(p.OuterTotal)
		}
		known := p.Attn + p.MoEPinned + p.MoEOuter + p.CacheRecord + p.Unembed
		otherMs := float64((decodeDur - known).Microseconds()) / 1000.0 / float64(p.Tokens)
		fmt.Fprintf(os.Stderr, "decode per-tok (%d tok): attn=%.1fms (qkv=%.1f cpu=%.1f wo=%.1f) moe_core=%.1fms moe_outer=%.1fms cache_rec=%.1fms unembed=%.1fms other=%.1fms | outer_hit=%.1f%% (%d/%d)\n",
			p.Tokens,
			float64(p.Attn.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.AttnQKV.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.AttnCPU.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.AttnWO.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.MoEPinned.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.MoEOuter.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.CacheRecord.Microseconds())/1000.0/float64(p.Tokens),
			float64(p.Unembed.Microseconds())/1000.0/float64(p.Tokens),
			otherMs,
			hitPct, p.OuterHits, p.OuterTotal)
	}
}

type chatBackend struct {
	m      *inkling2.Model
	tok    *tokenizer.TextTokenizer
	eos    int
	maxGen int
	maxCtx int
	think  string
	turn   int
}

func parseThinkEffort(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "0", "0.0", "none", "off", "false":
		return "0"
	case "minimal":
		return "0.1"
	case "low":
		return "0.2"
	case "medium":
		return "0.7"
	case "high", "1", "on", "true":
		return "0.9"
	case "xhigh", "max":
		return "0.99"
	default:
		return strings.TrimSpace(s)
	}
}

func (b *chatBackend) Generate(ctx context.Context, user string, emit func(string, string)) error {
	// Inkling-2 special tokens:
	// 200002=<|message_system|>, 200004=<|content_text|>, 200010=<|end_message|>,
	// 200000=<|message_user|>, 200001=<|message_model|>, 200006=<|content_model_end_sampling|>
	var ids []int
	if b.turn == 0 {
		eff := b.think
		if eff == "" {
			eff = "0"
		}
		sys, err := b.tok.Encode("Thinking effort level: " + eff)
		if err != nil {
			return err
		}
		ids = append(ids, 200002, 200004)
		ids = append(ids, sys...)
		ids = append(ids, 200010)
	}
	userIDs, err := b.tok.Encode(user)
	if err != nil {
		return err
	}
	ids = append(ids, 200000, 200004)
	ids = append(ids, userIDs...)
	eff := b.think
	if eff == "" {
		eff = "0"
	}
	if eff != "0" {
		ids = append(ids, 200010, 200001)
	} else {
		ids = append(ids, 200010, 200001, 200004)
	}
	b.turn++
	if b.maxCtx > 0 && b.m.Pos()+len(ids) >= b.maxCtx {
		return fmt.Errorf("context limit %d reached (pos=%d)", b.maxCtx, b.m.Pos())
	}
	emit("", fmt.Sprintf("prefill %d tokens (ctx %d/%d)...", len(ids), b.m.Pos()+len(ids), b.maxCtx))
	b.m.SetLog(func(s string) { emit("", s) })
	logits, err := b.m.Prefill(ids)
	if err != nil {
		return err
	}
	dec := &tokenizer.TextDecoder{Tokenizer: b.tok}
	t0 := time.Now()
	inThink := false
	hitEOS := false
	for i := 0; i < b.maxGen; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if b.maxCtx > 0 && b.m.Pos() >= b.maxCtx {
			emit("\n[context limit reached]", "")
			hitEOS = true
			break
		}
		next := argmax(logits)
		if next == b.eos {
			_, _ = b.m.Step(200010)
			hitEOS = true
			break
		}
		if next == 200010 {
			if inThink {
				if rest := dec.Flush(); rest != "" {
					emit(rest, "")
				}
				inThink = false
				emit("\n[/thinking]\n\n", "")
				logits, err = b.m.Step(next)
				if err != nil {
					return err
				}
				continue
			}
			_, _ = b.m.Step(200010)
			hitEOS = true
			break
		}
		if next == 200008 {
			inThink = true
			emit("[thinking]\n", "")
			logits, err = b.m.Step(next)
			if err != nil {
				return err
			}
			continue
		}
		if next == 200001 || next == 200004 {
			logits, err = b.m.Step(next)
			if err != nil {
				return err
			}
			continue
		}
		piece := dec.Push(next)
		if piece != "" {
			dt := time.Since(t0).Seconds()
			emit(piece, fmt.Sprintf("%.2f tok/s · %d tok · ctx %d/%d", float64(i+1)/maxFloat(dt, 1e-6), i+1, b.m.Pos()+1, b.maxCtx))
		}
		logits, err = b.m.Step(next)
		if err != nil {
			return err
		}
	}
	if rest := dec.Flush(); rest != "" {
		emit(rest, "")
	}
	if !hitEOS {
		emit(fmt.Sprintf("\n[max -n %d reached]", b.maxGen), "")
	}
	return nil
}

func logGen(n, pos, ctxMax int, started time.Time, last *time.Time) {
	if n < 1 || time.Since(*last) < time.Second {
		return
	}
	*last = time.Now()
	dt := time.Since(started).Seconds()
	ctx := fmt.Sprintf("ctx %d", pos)
	if ctxMax > 0 {
		ctx = fmt.Sprintf("ctx %d/%d", pos, ctxMax)
	}
	fmt.Fprintf(os.Stderr, "gen %d tok  %.1f tok/s  %s  %s\n",
		n, float64(n)/maxFloat(dt, 1e-6), ctx, time.Since(started).Round(100*time.Millisecond))
}

func argmax(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
