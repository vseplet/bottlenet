package inkling2

import (
	"os"
	"path/filepath"
	"testing"
)

func TestKVCheckpointRoundTrip(t *testing.T) {
	swa := NewAttentionCache(true, 8, 4, 4, 4)
	global := NewAttentionCache(false, 8, 32, 4, 4)
	m := &Model{
		pos: 3,
		caches: []*LayerCache{
			{Attn: swa, MLPConv: NewConvState(4, 4)},
			{Attn: global, MLPConv: NewConvState(4, 4)},
		},
	}
	swa.K[1] = 42
	swa.V[2] = 7
	swa.Len = 3
	global.KQ4[0] = 9
	global.VQ4[1] = 11
	global.Len = 3
	swa.KConv.histBuf.Float32Slice()[0] = 1.5
	m.caches[0].MLPConv.histBuf.Float32Slice()[1] = 2.5

	cp := m.CaptureKV()
	m.pos = 6
	swa.K[1] = 100
	swa.V[2] = 0
	global.KQ4[0] = 1
	global.VQ4[1] = 2
	swa.KConv.histBuf.Float32Slice()[0] = 0
	m.caches[0].MLPConv.histBuf.Float32Slice()[1] = 0
	swa.Len = 6

	m.RestoreKV(cp)
	if m.pos != 3 || swa.Len != 3 || global.Len != 3 {
		t.Fatalf("pos=%d swaLen=%d globalLen=%d", m.pos, swa.Len, global.Len)
	}
	if swa.K[1] != 42 || swa.V[2] != 7 {
		t.Fatalf("swa KV = %d %d", swa.K[1], swa.V[2])
	}
	if global.KQ4[0] != 9 || global.VQ4[1] != 11 {
		t.Fatalf("q4 KV = %d %d", global.KQ4[0], global.VQ4[1])
	}
	if swa.KConv.histBuf.Float32Slice()[0] != 1.5 {
		t.Fatalf("k conv = %v", swa.KConv.histBuf.Float32Slice()[0])
	}
	if m.caches[0].MLPConv.histBuf.Float32Slice()[1] != 2.5 {
		t.Fatalf("mlp conv = %v", m.caches[0].MLPConv.histBuf.Float32Slice()[1])
	}
}

func TestKVCheckpointSaveLoad(t *testing.T) {
	swa := NewAttentionCache(true, 8, 4, 4, 4)
	global := NewAttentionCache(false, 8, 32, 4, 4)
	m := &Model{
		pos: 3,
		caches: []*LayerCache{
			{Attn: swa, MLPConv: NewConvState(4, 4)},
			{Attn: global, MLPConv: NewConvState(4, 4)},
		},
	}
	swa.K[1] = 42
	swa.V[2] = 7
	swa.Len = 3
	global.KQ4[0] = 9
	global.VQ4[1] = 11
	global.Len = 3
	swa.KConv.histBuf.Float32Slice()[0] = 1.5

	cp := m.CaptureKV()
	dir := t.TempDir()
	path := filepath.Join(dir, "ckpt")
	if err := cp.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadKVCheckpoint(path)
	if err != nil {
		t.Fatal(err)
	}

	m.pos = 99
	swa.K[1] = 0
	m.RestoreKV(loaded)
	if m.pos != 3 || swa.Len != 3 {
		t.Fatalf("after load: pos=%d len=%d", m.pos, swa.Len)
	}
	if swa.K[1] != 42 || swa.V[2] != 7 {
		t.Fatalf("swa KV = %d %d", swa.K[1], swa.V[2])
	}
	if global.KQ4[0] != 9 || global.VQ4[1] != 11 {
		t.Fatalf("q4 KV = %d %d", global.KQ4[0], global.VQ4[1])
	}
	if swa.KConv.histBuf.Float32Slice()[0] != 1.5 {
		t.Fatalf("k conv = %v", swa.KConv.histBuf.Float32Slice()[0])
	}
	_ = os.Remove(path)
}
