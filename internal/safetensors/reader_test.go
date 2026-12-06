package safetensors

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fileBytes(header string, payload []byte) []byte {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, uint64(len(header)))
	b = append(b, header...)
	return append(b, payload...)
}

type measuredReader struct {
	*bytes.Reader
	bytes int
}

func (m *measuredReader) ReadAt(p []byte, off int64) (int, error) {
	n, err := m.Reader.ReadAt(p, off)
	m.bytes += n
	return n, err
}

func TestReadOnlyRequestedRow(t *testing.T) {
	b := fileBytes(`{"w":{"dtype":"U8","shape":[3,4],"data_offsets":[0,12]}}`, []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
	src := &measuredReader{Reader: bytes.NewReader(b)}
	r, err := NewReader(src, int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	before := src.bytes
	out := make([]byte, 4)
	if err := r.ReadRow("w", 1, out); err != nil {
		t.Fatal(err)
	}
	if src.bytes-before != 4 || !bytes.Equal(out, []byte{4, 5, 6, 7}) {
		t.Fatalf("row read: %v, bytes=%d", out, src.bytes-before)
	}
	meta, _ := r.Metadata("w")
	meta.Shape[0] = 999
	meta, _ = r.Metadata("w")
	if meta.Shape[0] != 3 {
		t.Fatal("caller mutated internal metadata")
	}
	for _, row := range []int64{-1, 3} {
		if r.ReadRow("w", row, out) == nil {
			t.Fatal("accepted invalid row")
		}
	}
	if r.ReadRow("w", 0, out[:3]) == nil {
		t.Fatal("accepted truncated destination")
	}
}

func TestReadRowsBounds(t *testing.T) {
	b := fileBytes(`{"w":{"dtype":"U8","shape":[3,4],"data_offsets":[0,12]}}`, []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
	r, err := NewReader(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	dst := make([]byte, 8)
	if err = r.ReadRows("w", 1, dst); err != nil || !bytes.Equal(dst, b[len(b)-8:]) {
		t.Fatalf("rows=%v err=%v", dst, err)
	}
	for _, tc := range []struct {
		first int64
		size  int
	}{{-1, 4}, {2, 8}, {0, 5}, {0, 0}, {3, 4}, {math.MaxInt64, 4}} {
		if r.ReadRows("w", tc.first, make([]byte, tc.size)) == nil {
			t.Fatalf("accepted invalid range %+v", tc)
		}
	}
}

func TestMalformedFiles(t *testing.T) {
	for name, header := range map[string]string{
		"overlap":       `{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}`,
		"hole":          `{"w":{"dtype":"U8","shape":[3],"data_offsets":[1,4]}}`,
		"size mismatch": `{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,4]}}`,
		"negative":      `{"w":{"dtype":"U8","shape":[-4],"data_offsets":[0,4]}}`,
		"overflow":      fmt.Sprintf(`{"w":{"dtype":"F64","shape":[%d,2],"data_offsets":[0,4]}}`, int64(math.MaxInt64)),
		"out of bounds": `{"w":{"dtype":"U8","shape":[5],"data_offsets":[0,5]}}`,
		"duplicate":     `{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}`,
		"missing shape": `{"w":{"dtype":"U8","data_offsets":[0,4]}}`,
		"unknown dtype": `{"w":{"dtype":"MYSTERY","shape":[4],"data_offsets":[0,4]}}`,
	} {
		t.Run(name, func(t *testing.T) {
			b := fileBytes(header, make([]byte, 4))
			if _, err := NewReader(bytes.NewReader(b), int64(len(b))); err == nil {
				t.Fatal("accepted malformed file")
			}
		})
	}
	for _, n := range []uint64{0, math.MaxUint64, maxHeaderBytes + 1} {
		b := make([]byte, 8)
		binary.LittleEndian.PutUint64(b, n)
		if _, err := NewReader(bytes.NewReader(b), 8); err == nil {
			t.Fatal("accepted invalid header size")
		}
	}
}

func TestLazyIndexAndMissingShard(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors.index.json")
	if err := os.WriteFile(path, []byte(`{"weight_map":{"ready":"a.safetensors","later":"b.safetensors"}}`), 0600); err != nil {
		t.Fatal(err)
	}
	b := fileBytes(`{"ready":{"dtype":"U8","shape":[1,4],"data_offsets":[0,4]}}`, []byte{1, 2, 3, 4})
	if err := os.WriteFile(filepath.Join(dir, "a.safetensors"), b, 0600); err != nil {
		t.Fatal(err)
	}
	s, err := OpenIndex(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if len(s.shards) != 0 {
		t.Fatal("opened shards eagerly")
	}
	if _, err := s.Metadata("ready"); err != nil {
		t.Fatal(err)
	}
	if len(s.shards) != 1 {
		t.Fatal("expected one opened shard")
	}
	if _, err := s.Metadata("later"); err == nil || !strings.Contains(err.Error(), "b.safetensors") {
		t.Fatalf("missing shard: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Metadata("ready"); err == nil {
		t.Fatal("accepted access after Close")
	}
}

func TestIndexRejectsPathTraversal(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.json")
	os.WriteFile(path, []byte(`{"weight_map":{"w":"../elsewhere.safetensors"}}`), 0600)
	if _, err := OpenIndex(path); err == nil {
		t.Fatal("accepted traversal")
	}
}
