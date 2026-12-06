package inkling2

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// KVCheckpoint is a full copy of the token state (position, short-conv
// history, sliding-window ring, and the live global KV prefix). Restoring it
// rewinds the model without recomputing the common prompt prefix.
type KVCheckpoint struct {
	pos   int
	slots []kvSlot
}

// Save writes the checkpoint to disk so it can be restored on a later server
// start, skipping the first-request prefill of the stable prompt prefix.
func (cp *KVCheckpoint) Save(path string) error {
	if cp == nil {
		return fmt.Errorf("kv checkpoint: nil")
	}
	var buf bytes.Buffer
	buf.WriteString(kvMagic)
	var u32 [4]byte
	var u64 [8]byte
	binary.LittleEndian.PutUint64(u64[:], uint64(cp.pos))
	buf.Write(u64[:])
	binary.LittleEndian.PutUint32(u32[:], uint32(len(cp.slots)))
	buf.Write(u32[:])
	writeF32Slice := func(s []float32) {
		binary.LittleEndian.PutUint32(u32[:], uint32(len(s)))
		buf.Write(u32[:])
		for _, v := range s {
			binary.LittleEndian.PutUint32(u32[:], math.Float32bits(v))
			buf.Write(u32[:])
		}
	}
	writeU16Slice := func(s []uint16) {
		binary.LittleEndian.PutUint32(u32[:], uint32(len(s)))
		buf.Write(u32[:])
		for _, v := range s {
			binary.LittleEndian.PutUint16(u32[:2], v)
			buf.Write(u32[:2])
		}
	}
	writeByteSlice := func(s []byte) {
		binary.LittleEndian.PutUint32(u32[:], uint32(len(s)))
		buf.Write(u32[:])
		buf.Write(s)
	}
	for _, s := range cp.slots {
		writeF32Slice(s.kConv)
		writeF32Slice(s.vConv)
		writeF32Slice(s.attnConv)
		writeF32Slice(s.mlpConv)
		writeU16Slice(s.k)
		writeU16Slice(s.v)
		writeByteSlice(s.kq4)
		writeByteSlice(s.vq4)
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf.Bytes(), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadKVCheckpoint reads a checkpoint previously written by Save.
func LoadKVCheckpoint(path string) (*KVCheckpoint, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	r := bytes.NewReader(data)
	if err := readExact(r, []byte(kvMagic)); err != nil {
		return nil, fmt.Errorf("kv checkpoint: bad magic: %w", err)
	}
	pos, err := readU64(r)
	if err != nil {
		return nil, err
	}
	nSlots, err := readU32(r)
	if err != nil {
		return nil, err
	}
	cp := &KVCheckpoint{pos: int(pos), slots: make([]kvSlot, nSlots)}
	readF32Slice := func() ([]float32, error) {
		n, err := readU32(r)
		if err != nil {
			return nil, err
		}
		out := make([]float32, n)
		for i := range out {
			v, err := readU32(r)
			if err != nil {
				return nil, err
			}
			out[i] = math.Float32frombits(v)
		}
		return out, nil
	}
	readU16Slice := func() ([]uint16, error) {
		n, err := readU32(r)
		if err != nil {
			return nil, err
		}
		out := make([]uint16, n)
		for i := range out {
			v, err := readU16(r)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}
	readByteSlice := func() ([]byte, error) {
		n, err := readU32(r)
		if err != nil {
			return nil, err
		}
		out := make([]byte, n)
		if err := readExact(r, out); err != nil {
			return nil, err
		}
		return out, nil
	}
	for i := range cp.slots {
		s := &cp.slots[i]
		if s.kConv, err = readF32Slice(); err != nil {
			return nil, err
		}
		if s.vConv, err = readF32Slice(); err != nil {
			return nil, err
		}
		if s.attnConv, err = readF32Slice(); err != nil {
			return nil, err
		}
		if s.mlpConv, err = readF32Slice(); err != nil {
			return nil, err
		}
		if s.k, err = readU16Slice(); err != nil {
			return nil, err
		}
		if s.v, err = readU16Slice(); err != nil {
			return nil, err
		}
		if s.kq4, err = readByteSlice(); err != nil {
			return nil, err
		}
		if s.vq4, err = readByteSlice(); err != nil {
			return nil, err
		}
	}
	return cp, nil
}

const kvMagic = "BNKV1"

func readExact(r *bytes.Reader, dst []byte) error {
	if _, err := io.ReadFull(r, dst); err != nil {
		return err
	}
	return nil
}

func readU64(r *bytes.Reader) (uint64, error) {
	var b [8]byte
	if err := readExact(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func readU32(r *bytes.Reader) (uint32, error) {
	var b [4]byte
	if err := readExact(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func readU16(r *bytes.Reader) (uint16, error) {
	var b [2]byte
	if err := readExact(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

type kvSlot struct {
	kConv, vConv, attnConv, mlpConv []float32
	k, v                            []uint16
	kq4, vq4                        []byte
}

// CaptureKV copies the live caches. The copy stays valid after later steps
// overwrite the Metal buffers.
func (m *Model) CaptureKV() *KVCheckpoint {
	if m == nil {
		return nil
	}
	cp := &KVCheckpoint{pos: m.pos, slots: make([]kvSlot, len(m.caches))}
	for i, lc := range m.caches {
		if lc == nil || lc.Attn == nil {
			continue
		}
		ac := lc.Attn
		slot := kvSlot{
			kConv:    cloneF32(convHist(ac.KConv)),
			vConv:    cloneF32(convHist(ac.VConv)),
			attnConv: cloneF32(convHist(ac.AttnConv)),
			mlpConv:  cloneF32(convHist(lc.MLPConv)),
		}
		switch {
		case ac.KVQ4Bytes > 0:
			n := m.pos * ac.KVQ4Bytes
			slot.kq4 = cloneBytes(prefixBytes(ac.KQ4, n))
			slot.vq4 = cloneBytes(prefixBytes(ac.VQ4, n))
		case ac.IsSWA:
			slot.k = cloneU16(ac.K)
			slot.v = cloneU16(ac.V)
		default:
			n := m.pos * ac.KVDim
			slot.k = cloneU16(prefixU16(ac.K, n))
			slot.v = cloneU16(prefixU16(ac.V, n))
		}
		cp.slots[i] = slot
	}
	return cp
}

// RestoreKV replaces the live caches with a checkpoint. Global KV past pos is
// left untouched; attention only reads 0..pos.
func (m *Model) RestoreKV(cp *KVCheckpoint) {
	if m == nil {
		return
	}
	if cp == nil {
		m.Reset()
		return
	}
	m.pos = cp.pos
	for i, slot := range cp.slots {
		if i >= len(m.caches) || m.caches[i] == nil || m.caches[i].Attn == nil {
			continue
		}
		lc := m.caches[i]
		ac := lc.Attn
		restoreConv(ac.KConv, slot.kConv)
		restoreConv(ac.VConv, slot.vConv)
		restoreConv(ac.AttnConv, slot.attnConv)
		restoreConv(lc.MLPConv, slot.mlpConv)
		ac.Len = cp.pos
		switch {
		case ac.KVQ4Bytes > 0:
			if cp.pos > 0 {
				ac.EnsureQ4Cap(cp.pos - 1)
			}
			copy(ac.KQ4, slot.kq4)
			copy(ac.VQ4, slot.vq4)
		case ac.IsSWA:
			copy(ac.K, slot.k)
			copy(ac.V, slot.v)
		default:
			if cp.pos > 0 {
				ac.EnsureBF16Cap(cp.pos - 1)
			}
			copy(ac.K, slot.k)
			copy(ac.V, slot.v)
		}
	}
}

func convHist(c *ConvState) []float32 {
	if c == nil || c.histBuf == nil {
		return nil
	}
	return c.histBuf.Float32Slice()
}

func restoreConv(c *ConvState, saved []float32) {
	dst := convHist(c)
	for i := range dst {
		dst[i] = 0
	}
	copy(dst, saved)
}

func prefixBytes(s []byte, n int) []byte {
	if n <= 0 || len(s) == 0 {
		return nil
	}
	if n > len(s) {
		n = len(s)
	}
	return s[:n]
}

func prefixU16(s []uint16, n int) []uint16 {
	if n <= 0 || len(s) == 0 {
		return nil
	}
	if n > len(s) {
		n = len(s)
	}
	return s[:n]
}

func cloneF32(s []float32) []float32 {
	if len(s) == 0 {
		return nil
	}
	out := make([]float32, len(s))
	copy(out, s)
	return out
}

func cloneU16(s []uint16) []uint16 {
	if len(s) == 0 {
		return nil
	}
	out := make([]uint16, len(s))
	copy(out, s)
	return out
}

func cloneBytes(s []byte) []byte {
	if len(s) == 0 {
		return nil
	}
	out := make([]byte, len(s))
	copy(out, s)
	return out
}
