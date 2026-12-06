package main

import (
	"math/rand"
	"testing"
)

func TestSampleTokenRepeatPenalty(t *testing.T) {
	logits := []float32{10.0, 9.5, 1.0}
	var buf []float32
	rng := rand.New(rand.NewSource(1))

	// Without penalty, token 0 wins.
	if got := sampleToken(logits, nil, nil, 1.0, 0.0, 0.0, 0.95, rng, &buf); got != 0 {
		t.Fatalf("expected token 0 without penalty, got %d", got)
	}

	// With repeat_penalty=1.08 on token 0: 10.0 / 1.08 = 9.259 < 9.5, so token 1 wins.
	if got := sampleToken(logits, []int{0}, nil, 1.08, 0.0, 0.0, 0.95, rng, &buf); got != 1 {
		t.Fatalf("expected token 1 with repeat_penalty on 0, got %d", got)
	}
}

func TestSampleTokenTemperatureAndTopP(t *testing.T) {
	// Two nearly equal logits; with temp=0.8 token 1 should be sampled at least once in 50 draws.
	logits := []float32{5.0, 4.9, -10.0}
	var buf []float32
	rng := rand.New(rand.NewSource(42))
	counts := map[int]int{}
	for i := 0; i < 50; i++ {
		tok := sampleToken(logits, nil, nil, 1.0, 0.0, 0.8, 0.95, rng, &buf)
		counts[tok]++
	}
	if counts[0] == 0 || counts[1] == 0 {
		t.Fatalf("expected both token 0 and 1 to be sampled with temp=0.8, got %v", counts)
	}
	if counts[2] != 0 {
		t.Fatalf("expected token 2 (-10.0) not to be sampled, got %v", counts)
	}
}
