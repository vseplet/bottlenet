// Chat rendering adapted from source/glm4_7.go.
package chatui

import (
	"context"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/glamour"
	"github.com/charmbracelet/glamour/styles"
	"github.com/charmbracelet/lipgloss"
	"strings"
	"sync"
)

var (
	userStyle  = lipgloss.NewStyle().Foreground(lipgloss.Color("45")).Background(lipgloss.Color("236")).Bold(true).Padding(0, 1)
	botStyle   = lipgloss.NewStyle().Foreground(lipgloss.Color("150"))
	metaStyle2 = lipgloss.NewStyle().Foreground(lipgloss.Color("244"))
	promptSty  = lipgloss.NewStyle().Foreground(lipgloss.Color("205")).Bold(true)
	sepSty     = lipgloss.NewStyle().Foreground(lipgloss.Color("238"))
)

type chatLine struct {
	who  int
	raw  string
	disp string
}

// chatStat — снимок метрик для футера чата. Диск-поля заполняются только на chatDone.
type chatStat struct{ text string }

func (s chatStat) render() string { return s.text }

type chatTok struct {
	text string
	st   chatStat
}
type chatDone struct {
	st  chatStat
	err error
}

type chatModel struct {
	backend Backend
	ctx     context.Context
	wg      sync.WaitGroup

	vp      viewport.Model
	input   textinput.Model
	md      *glamour.TermRenderer
	mdStyle string
	sub     chan tea.Msg

	history []chatLine
	cur     string
	prefill string
	stats   string
	info    string
	gen     bool

	width, height int
	ready         bool
}

// Backend emits text chunks and status while retaining conversation state.
type Backend interface {
	Generate(context.Context, string, func(string, string)) error
}

// Run retains the original bottlenet chat layout, Markdown and key bindings.
func Run(backend Backend, info string) error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ti := textinput.New()
	ti.Placeholder = "message…"
	ti.Prompt = ""
	ti.CharLimit = 4096
	ti.Focus()
	style := "dark"
	if !lipgloss.HasDarkBackground() {
		style = "light"
	}
	cm := &chatModel{backend: backend, ctx: ctx, input: ti, sub: make(chan tea.Msg, 32), vp: viewport.New(0, 0), mdStyle: style, info: info}
	_, err := tea.NewProgram(cm, tea.WithAltScreen(), tea.WithMouseCellMotion()).Run()
	cancel()
	cm.wg.Wait()
	return err
}
func (cm *chatModel) waitFor() tea.Cmd {
	return func() tea.Msg {
		select {
		case msg := <-cm.sub:
			return msg
		case <-cm.ctx.Done():
			return nil
		}
	}
}

func (cm *chatModel) Init() tea.Cmd { return textinput.Blink }
func (cm *chatModel) runGen(text string) {
	defer cm.wg.Done()
	send := func(msg tea.Msg) {
		select {
		case cm.sub <- msg:
		case <-cm.ctx.Done():
		}
	}
	status := ""
	err := cm.backend.Generate(cm.ctx, text, func(chunk, st string) { status = st; send(chatTok{chunk, chatStat{st}}) })
	send(chatDone{chatStat{status}, err})
}
func (cm *chatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		cm.width, cm.height = msg.Width, msg.Height
		cm.ready = true
		cm.layout()
		return cm, nil
	case tea.MouseMsg:
		var cmd tea.Cmd
		cm.vp, cmd = cm.vp.Update(msg)
		return cm, cmd
	case tea.KeyMsg:
		switch msg.String() {
		case "ctrl+c", "esc":
			return cm, tea.Quit
		case "pgup", "pgdown", "ctrl+u", "ctrl+d", "home", "end":
			var cmd tea.Cmd
			cm.vp, cmd = cm.vp.Update(msg)
			return cm, cmd
		case "enter":
			if cm.gen {
				return cm, nil
			}
			text := strings.TrimSpace(cm.input.Value())
			if text == "" {
				return cm, nil
			}
			cm.input.Reset()
			cm.history = append(cm.history, chatLine{who: 0, raw: text, disp: cm.renderDisp(0, text)})
			cm.cur = ""
			cm.gen = true
			cm.prefill = "…reading context"
			cm.refresh()
			cm.wg.Add(1)
			go cm.runGen(text)
			return cm, cm.waitFor()
		}
	case chatTok:
		cm.prefill = ""
		cm.cur += msg.text
		cm.stats = msg.st.render()
		cm.refresh()
		return cm, cm.waitFor()
	case chatDone:
		if msg.err != nil {
			cm.cur += "\nError: " + msg.err.Error()
		}
		cm.prefill = ""
		cm.history = append(cm.history, chatLine{who: 1, raw: cm.cur, disp: cm.renderDisp(1, cm.cur)})
		cm.cur = ""
		cm.gen = false
		cm.stats = msg.st.render()
		cm.refresh()
		return cm, nil
	}
	var cmd tea.Cmd
	cm.input, cmd = cm.input.Update(msg)
	return cm, cmd
}

func (cm *chatModel) layout() {
	h := cm.height - 4 // sep + prompt + 2 строки футера
	if h < 3 {
		h = 3
	}
	cm.vp.Width = cm.width
	cm.vp.Height = h
	cm.input.Width = max(1, cm.width-4)
	cm.makeRenderer()
	cm.rebuildDisp()
	cm.refresh()
}

func (cm *chatModel) wrapWidth() int {
	if cm.width > 4 {
		return cm.width
	}
	return 80
}

func (cm *chatModel) makeRenderer() {
	sc := styles.DarkStyleConfig
	if cm.mdStyle == "light" {
		sc = styles.LightStyleConfig
	}
	one := uint(1)
	sc.Document.Margin = &one
	sc.Document.BlockPrefix = ""
	sc.Document.BlockSuffix = ""
	r, err := glamour.NewTermRenderer(
		glamour.WithStyles(sc),
		glamour.WithWordWrap(cm.wrapWidth()),
	)
	if err == nil {
		cm.md = r
	}
}

func (cm *chatModel) renderMarkdown(s string) string {
	if cm.md == nil {
		return s
	}
	out, err := cm.md.Render(s)
	if err != nil {
		return s
	}
	return strings.Trim(out, "\n")
}

func (cm *chatModel) renderDisp(who int, raw string) string {
	if who == 0 {
		return userStyle.Width(cm.wrapWidth()).Render("[you] " + raw)
	}
	return cm.renderMarkdown(raw)
}

func (cm *chatModel) rebuildDisp() {
	for i := range cm.history {
		cm.history[i].disp = cm.renderDisp(cm.history[i].who, cm.history[i].raw)
	}
}

func (cm *chatModel) refresh() {
	if !cm.ready {
		return
	}
	var b strings.Builder
	for _, l := range cm.history {
		b.WriteString(l.disp)
		b.WriteString("\n\n")
	}
	if cm.gen {
		if cm.cur != "" {
			b.WriteString(botStyle.Width(cm.wrapWidth()).PaddingLeft(1).Render(cm.cur))
			b.WriteString("\n")
		}
		if cm.prefill != "" {
			b.WriteString(metaStyle2.PaddingLeft(1).Render(cm.prefill))
			b.WriteString("\n")
		}
	}
	cm.vp.SetContent(b.String())
	cm.vp.GotoBottom()
}

func (cm *chatModel) View() string {
	if !cm.ready {
		return "loading…"
	}
	sep := sepSty.Render(strings.Repeat("─", cm.width))
	prompt := lipgloss.NewStyle().PaddingLeft(1).Render(promptSty.Render("›") + " " + cm.input.View())
	stats := cm.stats
	if stats == "" {
		stats = "Enter to send · Ctrl-C to quit"
	}
	if cm.info != "" {
		stats = stats + " · " + cm.info
	}
	return cm.vp.View() + "\n" + sep + "\n" + prompt + "\n" +
		metaStyle2.PaddingLeft(1).Render(stats)
}
