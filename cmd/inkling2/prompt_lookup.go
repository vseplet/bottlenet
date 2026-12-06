package main

// promptLookupDraft searches history from newest to oldest for the most recent
// occurrence of an n-gram (n from maxGram down to minGram) whose last token is cur
// and preceding n-1 tokens match the tail of history. It returns up to maxDraft
// continuation tokens following the match (stopping before any stop token).
func promptLookupDraft(history []int, cur int, maxGram, minGram, maxDraft int, stopToks ...int) []int {
	if maxDraft <= 0 || len(history) < minGram {
		return nil
	}
	isStop := func(tok int) bool {
		for _, s := range stopToks {
			if tok == s {
				return true
			}
		}
		return false
	}
	hLen := len(history)
	for n := maxGram; n >= minGram; n-- {
		if hLen < n {
			continue
		}
		prefixLen := n - 1
		// Need at least 2 continuation tokens after `end` to beat Step(1) overhead.
		for end := hLen - 3; end >= prefixLen; end-- {
			if history[end] != cur {
				continue
			}
			match := true
			for k := 0; k < prefixLen; k++ {
				if history[end-prefixLen+k] != history[hLen-prefixLen+k] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			avail := hLen - (end + 1)
			if avail > maxDraft {
				avail = maxDraft
			}
			out := make([]int, 0, avail)
			for j := 0; j < avail; j++ {
				tok := history[end+1+j]
				if isStop(tok) {
					break
				}
				out = append(out, tok)
			}
			if len(out) >= 2 {
				return out
			}
		}
	}
	return nil
}
