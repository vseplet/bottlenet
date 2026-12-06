// Package safetensors reads bounded tensor slices without mapping or loading
// checkpoint payloads. Only headers are retained in memory.
package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

const maxHeaderBytes = 64 << 20

type Tensor struct {
	DType   string  `json:"dtype"`
	Shape   []int64 `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

func (t Tensor) ElementBytes() int {
	switch t.DType {
	case "BOOL", "I8", "U8", "F8_E4M3", "F8_E5M2", "F8_E8M0":
		return 1
	case "I16", "U16", "F16", "BF16":
		return 2
	case "I32", "U32", "F32":
		return 4
	case "I64", "U64", "F64":
		return 8
	}
	return 0
}

type Store interface {
	Metadata(name string) (Tensor, error)
	ReadRow(name string, row int64, dst []byte) error
	ReadVector(name string, dst []byte) error
}

type Reader struct {
	r       io.ReaderAt
	base    int64
	tensors map[string]Tensor
	closer  io.Closer
}

func Open(path string) (*Reader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	disablePageCache(f)
	stat, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	r, err := NewReader(f, stat.Size())
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	r.closer = f
	return r, nil
}

func NewReader(src io.ReaderAt, size int64) (*Reader, error) {
	if size < 8 {
		return nil, fmt.Errorf("truncated Safetensors prefix")
	}
	var prefix [8]byte
	if _, err := src.ReadAt(prefix[:], 0); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(prefix[:])
	if n == 0 || n > maxHeaderBytes || n > uint64(size-8) {
		return nil, fmt.Errorf("invalid Safetensors header size: %d", n)
	}
	header := make([]byte, int(n))
	if _, err := src.ReadAt(header, 8); err != nil {
		return nil, err
	}
	// Decode top-level members individually to reject duplicate tensor names.
	d := json.NewDecoder(bytes.NewReader(header))
	tok, err := d.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, fmt.Errorf("Safetensors header must be an object")
	}
	r := &Reader{r: src, base: 8 + int64(n), tensors: make(map[string]Tensor)}
	seen := make(map[string]bool)
	for d.More() {
		key, err := d.Token()
		if err != nil {
			return nil, err
		}
		name, ok := key.(string)
		if !ok || seen[name] {
			return nil, fmt.Errorf("invalid or duplicate tensor name %v", key)
		}
		seen[name] = true
		if name == "__metadata__" {
			var metadata map[string]string
			if err := d.Decode(&metadata); err != nil {
				return nil, err
			}
			continue
		}
		var t Tensor
		if err := d.Decode(&t); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if err := validate(t, size-r.base); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		r.tensors[name] = t
	}
	if _, err := d.Token(); err != nil {
		return nil, err
	}
	var trailing any
	if err := d.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("trailing data in Safetensors header")
	}
	// Every payload byte must belong to exactly one tensor. Sorting by end too
	// permits empty tensors at boundaries without treating them as overlaps.
	spans := make([]Tensor, 0, len(r.tensors))
	for _, t := range r.tensors {
		spans = append(spans, t)
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].Offsets[0] == spans[j].Offsets[0] {
			return spans[i].Offsets[1] < spans[j].Offsets[1]
		}
		return spans[i].Offsets[0] < spans[j].Offsets[0]
	})
	end := int64(0)
	for _, t := range spans {
		if t.Offsets[0] != end {
			return nil, fmt.Errorf("overlapping tensors or gap in payload")
		}
		end = t.Offsets[1]
	}
	if end != size-r.base {
		return nil, fmt.Errorf("payload size does not match header")
	}
	return r, nil
}

func validate(t Tensor, payload int64) error {
	width := t.ElementBytes()
	if width == 0 {
		return fmt.Errorf("unsupported dtype %q", t.DType)
	}
	if t.Shape == nil || len(t.Offsets) != 2 || t.Offsets[0] < 0 || t.Offsets[1] < t.Offsets[0] || t.Offsets[1] > payload {
		return fmt.Errorf("invalid shape or offsets (file may be incomplete)")
	}
	n := int64(1)
	for _, dim := range t.Shape {
		if dim < 0 || dim > 0 && n > math.MaxInt64/dim {
			return fmt.Errorf("invalid or overflowing tensor dimensions")
		}
		n *= dim
	}
	if n > math.MaxInt64/int64(width) || n*int64(width) != t.Offsets[1]-t.Offsets[0] {
		return fmt.Errorf("dtype/shape byte count does not match offsets")
	}
	return nil
}

func (r *Reader) Names() []string {
	names := make([]string, 0, len(r.tensors))
	for name := range r.tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (r *Reader) Metadata(name string) (Tensor, error) {
	t, ok := r.tensors[name]
	if !ok {
		return Tensor{}, fmt.Errorf("tensor %q not found", name)
	}
	t.Shape = append([]int64{}, t.Shape...)
	t.Offsets = append([]int64{}, t.Offsets...)
	return t, nil
}

func (r *Reader) ReadRow(name string, row int64, dst []byte) error {
	t, ok := r.tensors[name]
	if !ok {
		return fmt.Errorf("tensor %q not found", name)
	}
	if len(t.Shape) != 2 {
		return fmt.Errorf("%s: row access requires a matrix", name)
	}
	bytes := t.Shape[1] * int64(t.ElementBytes())
	if row < 0 || row >= t.Shape[0] || int64(len(dst)) != bytes {
		return fmt.Errorf("%s: invalid row or destination length", name)
	}
	_, err := r.r.ReadAt(dst, r.base+t.Offsets[0]+row*bytes)
	return err
}

// ReadRows reads a contiguous range in one ReaderAt call. The destination must
// contain a whole number of rows and cannot cross the tensor's boundary.
func (r *Reader) ReadRows(name string, first int64, dst []byte) error {
	t, ok := r.tensors[name]
	if !ok || len(t.Shape) != 2 {
		return fmt.Errorf("%s: row range requires a matrix", name)
	}
	stride := t.Shape[1] * int64(t.ElementBytes())
	if stride <= 0 || len(dst) == 0 || int64(len(dst))%stride != 0 || first < 0 || first > t.Shape[0] || int64(len(dst))/stride > t.Shape[0]-first {
		return fmt.Errorf("%s: invalid row range", name)
	}
	_, err := r.r.ReadAt(dst, r.base+t.Offsets[0]+first*stride)
	return err
}

func (r *Reader) Close() error {
	if r.closer != nil {
		return r.closer.Close()
	}
	return nil
}

// ReadVector reads a one-dimensional tensor into an exactly-sized buffer.
func (r *Reader) ReadVector(name string, dst []byte) error {
	t, ok := r.tensors[name]
	if !ok {
		return fmt.Errorf("tensor %q not found", name)
	}
	if len(t.Shape) != 1 || int64(len(dst)) != t.Offsets[1]-t.Offsets[0] {
		return fmt.Errorf("%s: expected vector and exactly-sized destination", name)
	}
	_, err := r.r.ReadAt(dst, r.base+t.Offsets[0])
	return err
}

// ReadAt reads a bounded byte range within any tensor (e.g. a slice of a 3D expert tensor).
func (r *Reader) ReadTensorAt(name string, offset int64, dst []byte) error {
	t, ok := r.tensors[name]
	if !ok {
		return fmt.Errorf("tensor %q not found", name)
	}
	size := t.Offsets[1] - t.Offsets[0]
	if offset < 0 || int64(len(dst)) > size-offset {
		return fmt.Errorf("%s: slice [%d:%d] out of bounds (size %d)", name, offset, offset+int64(len(dst)), size)
	}
	if len(dst) == 0 {
		return nil
	}
	_, err := r.r.ReadAt(dst, r.base+t.Offsets[0]+offset)
	return err
}
