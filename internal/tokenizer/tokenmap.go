package tokenizer

import (
	"encoding/json"
	"fmt"
	"golang.org/x/text/cases"
	"golang.org/x/text/language"
	"golang.org/x/text/unicode/norm"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

type TokenMap struct {
	Raw        []string
	Compressed []int
	Count      int
	decoder    map[rune]byte
}

func LoadTokenMap(path string) (*TokenMap, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc struct {
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
		Added []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
	}
	if err = json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	n := 0
	for _, id := range doc.Model.Vocab {
		n = max(n, id+1)
	}
	for _, a := range doc.Added {
		n = max(n, a.ID+1)
	}
	if n <= 0 || n > 1000000 {
		return nil, fmt.Errorf("invalid tokenizer vocabulary size %d", n)
	}
	t := &TokenMap{Raw: make([]string, n), Compressed: make([]int, n), decoder: make(map[rune]byte)}
	for s, id := range doc.Model.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("negative token ID")
		}
		t.Raw[id] = s
	}
	for _, a := range doc.Added {
		if a.ID < 0 {
			return nil, fmt.Errorf("negative token ID")
		}
		t.Raw[a.ID] = a.Content
	}
	extra := rune(256)
	for i := 0; i < 256; i++ {
		r := rune(i)
		if !(i >= 33 && i <= 126 || i >= 161 && i <= 172 || i >= 174) {
			r = extra
			extra++
		}
		t.decoder[r] = byte(i)
	}
	lower := cases.Lower(language.Und)
	keys := map[string]int{}
	for id, raw := range t.Raw {
		if raw == "" {
			return nil, fmt.Errorf("missing tokenizer ID %d", id)
		}
		decoded := t.Decode([]int{id})
		key := raw
		if utf8.ValidString(decoded) && !strings.ContainsRune(decoded, '\ufffd') {
			decomposed := norm.NFD.String(norm.NFKC.String(decoded))
			var sb strings.Builder
			for _, r := range decomposed {
				if !unicode.Is(unicode.M, r) {
					sb.WriteRune(r)
				}
			}
			s := lower.String(sb.String())
			sb.Reset()
			space := false
			for _, r := range s {
				if r == ' ' || r == '\t' || r == '\r' || r == '\n' {
					if !space {
						sb.WriteByte(' ')
					}
					space = true
				} else {
					sb.WriteRune(r)
					space = false
				}
			}
			s = sb.String()
			if s == " " {
				s = "\ue000"
			}
			s = strings.ReplaceAll(strings.TrimSpace(s), "\ue000", " ")
			if s == "" {
				s = decoded
			}
			key = s
		}
		v, ok := keys[key]
		if !ok {
			v = len(keys)
			keys[key] = v
		}
		t.Compressed[id] = v
	}
	t.Count = len(keys)
	return t, nil
}
func (t *TokenMap) Decode(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		if id < 0 || id >= len(t.Raw) {
			continue
		}
		for _, r := range t.Raw[id] {
			if v, ok := t.decoder[r]; ok {
				b.WriteByte(v)
			} else {
				b.WriteRune(r)
			}
		}
	}
	return b.String()
}
