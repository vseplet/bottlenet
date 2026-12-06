package main

import (
	"reflect"
	"testing"
)

func TestPromptLookupDraft(t *testing.T) {
	history := []int{10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30}
	// Tail is [10, 20, 30], cur = 40 -> 4-gram [10, 20, 30, 40] matches at index 0..3,
	// continuation is [50, 60, 70, 99].
	got := promptLookupDraft(history, 40, 4, 3, 4, 99)
	want := []int{50, 60, 70}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}

	// Prefers most recent match when repeated.
	history2 := []int{1, 2, 3, 4, 100, 101, 1, 2, 3, 4, 200, 201, 202, 203, 1, 2, 3}
	got2 := promptLookupDraft(history2, 4, 4, 3, 4)
	want2 := []int{200, 201, 202, 203}
	if !reflect.DeepEqual(got2, want2) {
		t.Fatalf("got %v, want %v", got2, want2)
	}

	// Returns nil when no match >= 2 continuation tokens.
	got3 := promptLookupDraft([]int{1, 2, 3, 4, 5}, 9, 4, 3, 4)
	if got3 != nil {
		t.Fatalf("expected nil, got %v", got3)
	}
}
