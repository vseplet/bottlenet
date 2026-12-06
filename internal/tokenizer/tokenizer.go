package tokenizer

import (
	"encoding/json"
	"fmt"
	"github.com/dlclark/regexp2"
	"os"
	"strings"
	"time"
	"unicode/utf8"
)

type TextTokenizer struct {
	Map     *TokenMap
	vocab   map[string]int
	ranks   map[[2]string]int
	splits  []*regexp2.Regexp
	encoder [256]rune
	special map[string]int
}

func LoadTextTokenizer(path string) (*TextTokenizer, error) {
	tm, err := LoadTokenMap(path)
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc struct {
		Model struct {
			Type   string
			Vocab  map[string]int
			Merges []json.RawMessage
		}
		Added []struct {
			ID         int
			Content    string
			SingleWord bool `json:"single_word"`
			LStrip     bool `json:"lstrip"`
			RStrip     bool `json:"rstrip"`
		} `json:"added_tokens"`
		Pre struct {
			Parts []struct {
				Type, Behavior string
				Invert         bool
				Pattern        struct{ Regex string }
			} `json:"pretokenizers"`
		} `json:"pre_tokenizer"`
	}
	if err = json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	if doc.Model.Type != "BPE" {
		return nil, fmt.Errorf("expected BPE tokenizer")
	}
	t := &TextTokenizer{Map: tm, vocab: doc.Model.Vocab, ranks: map[[2]string]int{}, special: map[string]int{}}
	for r, v := range tm.decoder {
		t.encoder[v] = r
	}
	for rank, raw := range doc.Model.Merges {
		var pair []string
		if len(raw) > 0 && raw[0] == '"' {
			var joined string
			if err := json.Unmarshal(raw, &joined); err != nil {
				return nil, err
			}
			pair = strings.Split(joined, " ")
		} else if err := json.Unmarshal(raw, &pair); err != nil {
			return nil, err
		}
		if len(pair) != 2 {
			return nil, fmt.Errorf("invalid BPE merge")
		}
		t.ranks[[2]string{pair[0], pair[1]}] = rank
	}
	for _, a := range doc.Added {
		if a.SingleWord || a.LStrip || a.RStrip {
			return nil, fmt.Errorf("unsupported added-token boundary rules")
		}
		t.special[a.Content] = a.ID
	}
	for _, part := range doc.Pre.Parts {
		if part.Type == "ByteLevel" {
			continue
		}
		if part.Type != "Split" || part.Behavior != "Isolated" || part.Invert {
			return nil, fmt.Errorf("unsupported pre-tokenizer")
		}
		re, err := regexp2.Compile(part.Pattern.Regex, 0)
		if err != nil {
			return nil, err
		}
		re.MatchTimeout = time.Second
		t.splits = append(t.splits, re)
	}
	return t, nil
}
func (t *TextTokenizer) encodePlain(text string) ([]int, error) {
	chunks := []string{text}
	for _, re := range t.splits {
		var next []string
		for _, s := range chunks {
			runes := []rune(s)
			pos := 0
			m, err := re.FindStringMatch(s)
			if err != nil {
				return nil, err
			}
			for m != nil {
				if m.Index > pos {
					next = append(next, string(runes[pos:m.Index]))
				}
				if m.Length > 0 {
					next = append(next, m.String())
				}
				pos = m.Index + m.Length
				m, err = re.FindNextMatch(m)
				if err != nil {
					return nil, err
				}
			}
			if pos < len(runes) {
				next = append(next, string(runes[pos:]))
			}
		}
		chunks = next
	}
	var ids []int
	for _, chunk := range chunks {
		parts := make([]string, len(chunk))
		for i, b := range []byte(chunk) {
			parts[i] = string(t.encoder[b])
		}
		for len(parts) > 1 {
			best, rank := -1, int(^uint(0)>>1)
			for i := 0; i+1 < len(parts); i++ {
				if r, ok := t.ranks[[2]string{parts[i], parts[i+1]}]; ok && r < rank {
					best, rank = i, r
				}
			}
			if best < 0 {
				break
			}
			parts[best] += parts[best+1]
			parts = append(parts[:best+1], parts[best+2:]...)
		}
		for _, part := range parts {
			id, ok := t.vocab[part]
			if !ok {
				return nil, fmt.Errorf("missing BPE piece %q", part)
			}
			ids = append(ids, id)
		}
	}
	return ids, nil
}

// Encode recognizes explicit special tokens. ChatTurn encodes user text as plain
// BPE so role markers typed by the user cannot alter message framing.
func (t *TextTokenizer) Encode(text string) ([]int, error) {
	var ids []int
	for len(text) > 0 {
		at, n, id := len(text), 0, 0
		for s, v := range t.special {
			p := strings.Index(text, s)
			if p >= 0 && (p < at || p == at && len(s) > n) {
				at, n, id = p, len(s), v
			}
		}
		plain, err := t.encodePlain(text[:at])
		if err != nil {
			return nil, err
		}
		ids = append(ids, plain...)
		if n == 0 {
			break
		}
		ids = append(ids, id)
		text = text[at+n:]
	}
	return ids, nil
}
func (t *TextTokenizer) ChatTurn(text string, first bool) ([]int, error) {
	ids := []int{}
	appendSpecial := func(s string) error {
		id, ok := t.special[s]
		if !ok {
			return fmt.Errorf("missing chat token %s", s)
		}
		ids = append(ids, id)
		return nil
	}
	if first {
		if err := appendSpecial("<｜begin▁of▁sentence｜>"); err != nil {
			return nil, err
		}
	}
	if err := appendSpecial("<｜User｜>"); err != nil {
		return nil, err
	}
	plain, err := t.encodePlain(text)
	if err != nil {
		return nil, err
	}
	ids = append(ids, plain...)
	for _, s := range []string{"<｜Assistant｜>", "</think>"} {
		if err = appendSpecial(s); err != nil {
			return nil, err
		}
	}
	return ids, nil
}

type TextDecoder struct {
	Tokenizer *TextTokenizer
	pending   string
}

func (d *TextDecoder) Push(id int) string {
	d.pending += d.Tokenizer.Map.Decode([]int{id})
	n := 0
	for n < len(d.pending) && utf8.FullRuneInString(d.pending[n:]) {
		_, size := utf8.DecodeRuneInString(d.pending[n:])
		n += size
	}
	out := strings.ToValidUTF8(d.pending[:n], "�")
	d.pending = d.pending[n:]
	return out
}
func (d *TextDecoder) Flush() string {
	out := strings.ToValidUTF8(d.pending, "�")
	d.pending = ""
	return out
}
