package chatui

import (
	"context"
	"time"
)

// LegacyBackend connects the existing GLM and DeepSeek V2 session APIs.
type LegacyBackend struct {
	BeginDecode func()
	FinishStats func(int, time.Duration) string
	Encode      func(string, bool) []int
	Prefill     func([]int) []float32
	Decode      func(int) []float32
	Pos         func() int
	Trim        func(int)
	IsEOS       func(int) bool
	NewDecoder  func() func(int) string
	Progress    func(func(string))
	Stats       func(int, time.Duration) string
	MaxTokens   int
	started     bool
}

func (b *LegacyBackend) Generate(ctx context.Context, text string, emit func(string, string)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	ids := b.Encode(text, !b.started)
	b.Progress(func(s string) {
		if ctx.Err() == nil {
			emit("", s)
		}
	})
	defer b.Progress(nil)
	logits := b.Prefill(ids)
	b.started = true
	start := b.Pos()
	decode := b.NewDecoder()
	t0 := time.Now()
	if b.BeginDecode != nil {
		b.BeginDecode()
	}
	n := 0
	defer func() { b.Trim(start + n) }()
	for n < b.MaxTokens {
		if err := ctx.Err(); err != nil {
			return err
		}
		best := 0
		for i, v := range logits {
			if v > logits[best] {
				best = i
			}
		}
		if b.IsEOS(best) {
			break
		}
		n++
		emit(decode(best), b.Stats(n, time.Since(t0)))
		if n < b.MaxTokens {
			logits = b.Decode(best)
		}
	}
	b.Trim(start + n)
	status := b.Stats(n, time.Since(t0))
	if b.FinishStats != nil {
		status = b.FinishStats(n, time.Since(t0))
	}
	emit("", status)
	return nil
}
