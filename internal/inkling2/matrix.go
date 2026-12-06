package inkling2

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

type WeightKind int

const (
	KindF32   WeightKind = 0
	KindBF16  WeightKind = 1
	KindNVFP4 WeightKind = 2 // E2M1 packed U8 + F8_E4M3 per-16 scale * globalScale
	KindMXFP8 WeightKind = 3 // F8_E4M3 + UE8M0 per-32 row-wise scale
	KindQ8_0  WeightKind = 4 // int8 + FP16 scale per 32 weights
	KindGGML  WeightKind = 5 // native GGML compressed block format (Q2_0, NVFP4, IQ1_S, IQ2_*)
)

type tensorSliceReader interface {
	ReadTensorAt(name string, offset int64, dst []byte) error
}

// Matrix represents a 2D weight matrix or a 2D slice of a 3D expert tensor.
type Matrix struct {
	store       safetensors.Store
	name        string
	scaleName   string
	kind        WeightKind
	rows, cols  int
	rowBytes    int
	scaleBytes  int
	rawOffset   int64
	scaleOffset int64
	globalScale float32
	ggmlType    int
	splitGateUp bool

	mu       sync.RWMutex
	pinned   []byte
	pinScale []byte
	rawBuf   *SharedBuf
	scaleBuf *SharedBuf
}

func OpenMatrix(store safetensors.Store, name string) (*Matrix, error) {
	t, err := store.Metadata(name)
	if err != nil {
		return nil, err
	}
	if len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 {
		return nil, fmt.Errorf("%s: expected 2D matrix, got %v", name, t.Shape)
	}
	var kind WeightKind
	switch t.DType {
	case "F32":
		kind = KindF32
	case "BF16":
		kind = KindBF16
	default:
		return nil, fmt.Errorf("%s: unsupported plain dtype %s", name, t.DType)
	}
	cols := int(t.Shape[1])
	return &Matrix{
		store:       store,
		name:        name,
		kind:        kind,
		rows:        int(t.Shape[0]),
		cols:        cols,
		rowBytes:    cols * t.ElementBytes(),
		globalScale: 1.0,
	}, nil
}

func OpenExpertSlice(store safetensors.Store, name, scaleName string, kind WeightKind, expertIdx, rowStart, rows, cols int, globalScale float32) *Matrix {
	var rowBytes, scaleBytes int
	switch kind {
	case KindNVFP4:
		rowBytes = cols / 2
		scaleBytes = cols / 16
	case KindMXFP8:
		rowBytes = cols
		scaleBytes = cols / 32
	}
	return &Matrix{
		store:       store,
		name:        name,
		scaleName:   scaleName,
		kind:        kind,
		rows:        rows,
		cols:        cols,
		rowBytes:    rowBytes,
		scaleBytes:  scaleBytes,
		rawOffset:   int64(expertIdx)*int64(rows)*int64(rowBytes) + int64(rowStart)*int64(rowBytes),
		scaleOffset: int64(expertIdx)*int64(rows)*int64(scaleBytes) + int64(rowStart)*int64(scaleBytes),
		globalScale: globalScale,
	}
}

// OpenExpertSliceFull opens a slice within a 3D tensor [experts, totalRows, packedCols]
// where totalRows may be larger than rows (e.g., w13_weight has totalRows = 2*intermediate).
func OpenExpertSliceFull(store safetensors.Store, name, scaleName string, kind WeightKind, expertIdx, totalRows, rowStart, rows, cols int, globalScale float32) *Matrix {
	m := OpenExpertSlice(store, name, scaleName, kind, expertIdx, rowStart, rows, cols, globalScale)
	m.rawOffset = (int64(expertIdx)*int64(totalRows) + int64(rowStart)) * int64(m.rowBytes)
	m.scaleOffset = (int64(expertIdx)*int64(totalRows) + int64(rowStart)) * int64(m.scaleBytes)
	return m
}

func OpenGGMLExpertSlice(store safetensors.Store, name string, ggmlType int, splitGateUp bool, expertIdx, rows, cols int, globalScale float32) *Matrix {
	blck, tsz := ggmlTypeInfo(ggmlType)
	if blck <= 0 {
		blck = 1
	}
	rowBytes := (cols / int(blck)) * int(tsz)
	return &Matrix{
		store:       store,
		name:        name,
		kind:        KindGGML,
		rows:        rows,
		cols:        cols,
		rowBytes:    rowBytes,
		rawOffset:   int64(expertIdx) * int64(rows) * int64(rowBytes),
		globalScale: globalScale,
		ggmlType:    ggmlType,
		splitGateUp: splitGateUp,
	}
}

func (m *Matrix) GGMLType() int     { return m.ggmlType }
func (m *Matrix) SplitGateUp() bool { return m.splitGateUp }

func (m *Matrix) Bytes() int64 {
	return int64(m.rows) * int64(m.rowBytes+m.scaleBytes)
}

func (m *Matrix) IsPinned() bool {
	m.mu.RLock()
	ok := m.pinned != nil
	m.mu.RUnlock()
	return ok
}

func (m *Matrix) Shape() (int, int) { return m.rows, m.cols }

func (m *Matrix) Pin() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.pinned != nil {
		return nil
	}
	rb := allocSharedBuf(m.rows * m.rowBytes)
	if err := m.readRange(m.name, m.rawOffset, rb.Bytes()); err != nil {
		freeSharedBuf(rb)
		return err
	}
	var sb *SharedBuf
	if m.scaleBytes > 0 {
		sb = allocSharedBuf(m.rows * m.scaleBytes)
		if err := m.readRange(m.scaleName, m.scaleOffset, sb.Bytes()); err != nil {
			freeSharedBuf(rb)
			freeSharedBuf(sb)
			return err
		}
	}
	m.rawBuf = rb
	m.scaleBuf = sb
	m.pinned = rb.Bytes()
	m.pinScale = sb.Bytes()
	return nil
}

// PinWithData pins pre-read SharedBufs directly without re-reading from disk.
func (m *Matrix) PinWithData(rb, sb *SharedBuf) {
	m.mu.Lock()
	if m.pinned == nil {
		m.rawBuf = rb
		m.scaleBuf = sb
		m.pinned = rb.Bytes()
		m.pinScale = sb.Bytes()
	}
	m.mu.Unlock()
}

var readBufMu sync.Mutex
var readBufFree = map[int][]*SharedBuf{}
var readBufBytes int

const readBufLimit = 128 << 20

func getReadBuf(n int) *SharedBuf {
	if n == 0 {
		return nil
	}
	readBufMu.Lock()
	list := readBufFree[n]
	if len(list) > 0 {
		b := list[len(list)-1]
		list[len(list)-1] = nil
		readBufFree[n] = list[:len(list)-1]
		readBufBytes -= n
		readBufMu.Unlock()
		return b
	}
	readBufMu.Unlock()
	return allocSharedBuf(n)
}

func putReadBuf(b *SharedBuf) {
	if b == nil {
		return
	}
	n := len(b.Bytes())
	if n == 0 || n > readBufLimit {
		freeSharedBuf(b)
		return
	}
	readBufMu.Lock()
	if readBufBytes+n <= readBufLimit {
		readBufFree[n] = append(readBufFree[n], b)
		readBufBytes += n
		readBufMu.Unlock()
		return
	}
	readBufMu.Unlock()
	freeSharedBuf(b)
}

// ReadFull reads the entire matrix in 1 (or 2 with scales) contiguous pread calls
// into pooled Metal-shared buffers (zero-copy for GPU & zero OS page faults).
func (m *Matrix) ReadFull() (*SharedBuf, *SharedBuf, error) {
	rb := getReadBuf(m.rows * m.rowBytes)
	if err := m.readRange(m.name, m.rawOffset, rb.Bytes()); err != nil {
		putReadBuf(rb)
		return nil, nil, err
	}
	var sb *SharedBuf
	if m.scaleBytes > 0 {
		sb = getReadBuf(m.rows * m.scaleBytes)
		if err := m.readRange(m.scaleName, m.scaleOffset, sb.Bytes()); err != nil {
			putReadBuf(rb)
			putReadBuf(sb)
			return nil, nil, err
		}
	}
	return rb, sb, nil
}

// MatVecData computes y = M*x using provided raw/scale buffers (single-threaded).
func (m *Matrix) MatVecData(raw, sc []byte, x, y []float32) {
	if m.kind == KindGGML {
		m.matVecGGML(raw, 0, m.rows, x, y)
		return
	}
	packedMatTriple(int(m.kind), m.globalScale, raw, sc, m.cols, x, y, nil, nil, nil, nil)
}

func (m *Matrix) matVecGGML(raw []byte, first, end int, x, y []float32) {
	rowF32 := make([]float32, m.cols)
	half := m.rows / 2
	for r := first; r < end; r++ {
		srcR := r
		if m.splitGateUp {
			if r&1 == 0 {
				srcR = r >> 1
			} else {
				srcR = half + (r >> 1)
			}
		}
		off := srcR * m.rowBytes
		_ = ggmlDequantToF32(m.ggmlType, raw[off:off+m.rowBytes], rowF32)
		var sum float32
		for c, w := range rowF32 {
			sum += w * x[c]
		}
		y[r-first] = sum * m.globalScale
	}
}

// MatVecRows computes y[first:end] = M[first:end]*x using pinned weights.
func (m *Matrix) MatVecRows(first, end int, x, y []float32) {
	m.mu.RLock()
	pinned := m.pinned
	pinScale := m.pinScale
	m.mu.RUnlock()
	if m.kind == KindGGML {
		m.matVecGGML(pinned, first, end, x, y[first:end])
		return
	}
	raw := pinned[first*m.rowBytes : end*m.rowBytes]
	var sc []byte
	if m.scaleBytes > 0 {
		sc = pinScale[first*m.scaleBytes : end*m.scaleBytes]
	}
	packedMatTriple(int(m.kind), m.globalScale, raw, sc, m.cols, x, y[first:end], nil, nil, nil, nil)
}

func (m *Matrix) Unpin() {
	m.mu.Lock()
	rb, sb := m.rawBuf, m.scaleBuf
	m.pinned = nil
	m.pinScale = nil
	m.rawBuf = nil
	m.scaleBuf = nil
	m.mu.Unlock()
	putReadBuf(rb)
	putReadBuf(sb)
}

// QuantizeQ8 converts a pinned BF16 matrix in-place to Q8_0 (1.0625 bytes/weight)
// in Metal-shared memory, freeing the original BF16 buffer.
func (m *Matrix) QuantizeQ8() {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.pinned == nil || m.kind != KindBF16 || m.cols%32 != 0 || m.rows*m.cols < 1<<20 {
		return
	}
	nb := m.cols / 32
	rb := allocSharedBuf(m.rows * m.cols)
	sb := allocSharedBuf(m.rows * nb * 2)
	bf16ToQ8_0(m.pinned, rb.Bytes(), sb.Bytes(), m.rows, m.cols)
	oldRB, oldSB := m.rawBuf, m.scaleBuf
	m.kind = KindQ8_0
	m.rowBytes = m.cols
	m.scaleBytes = nb * 2
	m.rawBuf = rb
	m.scaleBuf = sb
	m.pinned = rb.Bytes()
	m.pinScale = sb.Bytes()
	freeSharedBuf(oldRB)
	freeSharedBuf(oldSB)
}

func (m *Matrix) readRange(name string, offset int64, dst []byte) error {
	if sr, ok := m.store.(tensorSliceReader); ok {
		return sr.ReadTensorAt(name, offset, dst)
	}
	return fmt.Errorf("%s: store does not implement ReadTensorAt", name)
}

func (m *Matrix) ReadRow(row int, dst []float32) error {
	if row < 0 || row >= m.rows || len(dst) != m.cols {
		return fmt.Errorf("%s: invalid row %d or len %d", m.name, row, len(dst))
	}
	m.mu.RLock()
	pinned := m.pinned
	m.mu.RUnlock()
	var raw []byte
	if pinned != nil {
		off := row * m.rowBytes
		raw = pinned[off : off+m.rowBytes]
	} else {
		raw = make([]byte, m.rowBytes)
		if err := m.readRange(m.name, m.rawOffset+int64(row)*int64(m.rowBytes), raw); err != nil {
			return err
		}
	}
	switch m.kind {
	case KindF32:
		decodeF32Slice(dst, raw)
	case KindBF16:
		decodeBF16Slice(dst, raw)
	default:
		return fmt.Errorf("%s: ReadRow not supported for quantized kind %d", m.name, m.kind)
	}
	return nil
}

func (m *Matrix) MatVec(x, y []float32) error {
	m.mu.RLock()
	pinned := m.pinned
	pinScale := m.pinScale
	m.mu.RUnlock()
	if pinned != nil {
		if m.rows*m.cols >= 10<<20 && metalRunMatrix(m, x, y) {
			return nil
		}
		if m.kind >= KindBF16 && m.kind != KindGGML {
			packedMatVecParallel(int(m.kind), m.globalScale, pinned, pinScale, m.cols, x, y)
			return nil
		}
	}
	return m.LinearBatch([][]float32{x}, [][]float32{y})
}

var tilePool = sync.Pool{New: func() any { return new(tileScratch) }}

type tileScratch struct {
	raw, scales []byte
}

func (m *Matrix) LinearBatch(xs, outs [][]float32) error {
	if len(xs) == 0 {
		return nil
	}
	m.mu.RLock()
	pinned := m.pinned
	pinScale := m.pinScale
	m.mu.RUnlock()
	if pinned != nil && m.kind == KindQ8_0 && len(xs) >= 2 && metalRunQ8Gemm(m, xs, outs) {
		return nil
	}
	if pinned != nil && len(xs) >= 2 && len(xs) <= 8 && m.rows*m.cols >= 4<<20 && metalRunMatMulti(m, xs, outs) {
		return nil
	}

	workers := runtime.GOMAXPROCS(0)
	if m.rows*m.cols*len(xs) < 131072 {
		workers = 1
	}
	chunk := 64
	if m.rows >= 16384 {
		chunk = 256
	}

	var errMu sync.Mutex
	var firstErr error
	globalPool.parallelChunks(m.rows, chunk, workers, func(first, end int) {
		n := end - first
		var raw, sc []byte
		if pinned != nil {
			raw = pinned[first*m.rowBytes : end*m.rowBytes]
			if m.scaleBytes > 0 {
				sc = pinScale[first*m.scaleBytes : end*m.scaleBytes]
			}
		} else {
			ts := tilePool.Get().(*tileScratch)
			defer tilePool.Put(ts)
			needRaw := n * m.rowBytes
			if cap(ts.raw) < needRaw {
				ts.raw = make([]byte, needRaw)
			}
			raw = ts.raw[:needRaw]
			if err := m.readRange(m.name, m.rawOffset+int64(first)*int64(m.rowBytes), raw); err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
				return
			}
			if m.scaleBytes > 0 {
				needSc := n * m.scaleBytes
				if cap(ts.scales) < needSc {
					ts.scales = make([]byte, needSc)
				}
				sc = ts.scales[:needSc]
				if err := m.readRange(m.scaleName, m.scaleOffset+int64(first)*int64(m.scaleBytes), sc); err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					errMu.Unlock()
					return
				}
			}
		}
		if m.kind == KindGGML && pinned != nil {
			for i := 0; i < len(xs); i++ {
				m.matVecGGML(pinned, first, end, xs[i], outs[i][first:end])
			}
			return
		}
		for i := 0; i < len(xs); i += 3 {
			var x2, o2, x3, o3 []float32
			if i+1 < len(xs) {
				x2, o2 = xs[i+1], outs[i+1][first:end]
			}
			if i+2 < len(xs) {
				x3, o3 = xs[i+2], outs[i+2][first:end]
			}
			packedMatTriple(int(m.kind), m.globalScale, raw, sc, m.cols, xs[i], outs[i][first:end], x2, o2, x3, o3)
		}
	})
	return firstErr
}

func LoadVector(store safetensors.Store, name string) ([]float32, error) {
	t, err := store.Metadata(name)
	if err != nil {
		return nil, err
	}
	n := int64(1)
	for _, d := range t.Shape {
		n *= d
	}
	raw := make([]byte, n*int64(t.ElementBytes()))
	if sr, ok := store.(tensorSliceReader); ok {
		if err := sr.ReadTensorAt(name, 0, raw); err != nil {
			return nil, err
		}
	} else if err := store.ReadVector(name, raw); err != nil {
		return nil, err
	}
	out := make([]float32, n)
	switch t.DType {
	case "F32":
		decodeF32Slice(out, raw)
	case "BF16":
		decodeBF16Slice(out, raw)
	default:
		return nil, fmt.Errorf("%s: unsupported vector dtype %s", name, t.DType)
	}
	return out, nil
}

func ReadF32Scalar(store safetensors.Store, name string) (float32, error) {
	v, err := LoadVector(store, name)
	if err != nil {
		return 0, err
	}
	if len(v) != 1 {
		return 0, fmt.Errorf("%s: expected 1 scalar, got %d", name, len(v))
	}
	return v[0], nil
}

func ReadF32At(raw []byte, idx int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(raw[idx*4:]))
}
