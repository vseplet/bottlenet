package chatui

import (
	"context"
	"errors"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"strings"
	"testing"
	"time"
)

type testBackend struct{ calls int }

func (b *testBackend) Generate(ctx context.Context, text string, emit func(string, string)) error {
	b.calls++
	emit("answer: "+text, "1 tok")
	if b.calls == 2 {
		return errors.New("test failure")
	}
	return nil
}
func TestSharedChatTurnsAndError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b := &testBackend{}
	cm := &chatModel{backend: b, ctx: ctx, input: textinput.New(), sub: make(chan tea.Msg, 8), vp: viewport.New(80, 20), mdStyle: "dark"}
	cm.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
	for _, text := range []string{"first", "second"} {
		cm.input.SetValue(text)
		_, cmd := cm.Update(tea.KeyMsg{Type: tea.KeyEnter})
		for cm.gen {
			result := make(chan tea.Msg, 1)
			go func() { result <- cmd() }()
			select {
			case msg := <-result:
				_, cmd = cm.Update(msg)
			case <-time.After(5 * time.Second):
				t.Fatal("generation hung")
			}
		}
	}
	cm.wg.Wait()
	if len(cm.history) != 4 || !strings.Contains(cm.history[3].raw, "test failure") {
		t.Fatalf("history: %+v", cm.history)
	}
	if !strings.Contains(ansi.Strip(cm.View()), "answer: second") {
		t.Fatal("answer missing from viewport")
	}
	cancel()
	if msg := cm.waitFor()(); msg != nil {
		t.Fatal("cancelled wait returned message")
	}
}
