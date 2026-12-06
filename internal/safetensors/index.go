package safetensors

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

// Index opens shards lazily: accessing an available tensor does not require
// every checkpoint shard to have finished downloading. Close after all readers
// have finished; ReadRow/Metadata may run concurrently, Close may not.
type Index struct {
	dir     string
	weights map[string]string
	mu      sync.Mutex
	shards  map[string]*Reader
	closed  bool
}

func OpenIndex(path string) (*Index, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxHeaderBytes+1))
	if err != nil {
		return nil, err
	}
	if len(b) > maxHeaderBytes {
		return nil, fmt.Errorf("checkpoint index exceeds size limit")
	}
	var data struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(b, &data); err != nil {
		return nil, err
	}
	if len(data.WeightMap) == 0 {
		return nil, fmt.Errorf("empty checkpoint weight_map")
	}
	for _, shard := range data.WeightMap {
		if filepath.Base(shard) != shard || filepath.Ext(shard) != ".safetensors" {
			return nil, fmt.Errorf("invalid shard filename %q", shard)
		}
	}
	return &Index{dir: filepath.Dir(path), weights: data.WeightMap, shards: make(map[string]*Reader)}, nil
}

func (s *Index) reader(name string) (*Reader, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("checkpoint index is closed")
	}
	file, ok := s.weights[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not in index", name)
	}
	if r := s.shards[file]; r != nil {
		return r, nil
	}
	r, err := Open(filepath.Join(s.dir, file))
	if err != nil {
		return nil, fmt.Errorf("tensor %q: %w", name, err)
	}
	s.shards[file] = r
	return r, nil
}

func (s *Index) Names() []string {
	names := make([]string, 0, len(s.weights))
	for name := range s.weights {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (s *Index) Metadata(name string) (Tensor, error) {
	r, err := s.reader(name)
	if err != nil {
		return Tensor{}, err
	}
	return r.Metadata(name)
}

func (s *Index) ReadRow(name string, row int64, dst []byte) error {
	r, err := s.reader(name)
	if err != nil {
		return err
	}
	return r.ReadRow(name, row, dst)
}

func (s *Index) ReadRows(name string, first int64, dst []byte) error {
	r, err := s.reader(name)
	if err != nil {
		return err
	}
	return r.ReadRows(name, first, dst)
}

func (s *Index) ReadVector(name string, dst []byte) error {
	r, err := s.reader(name)
	if err != nil {
		return err
	}
	return r.ReadVector(name, dst)
}

func (s *Index) ReadTensorAt(name string, offset int64, dst []byte) error {
	r, err := s.reader(name)
	if err != nil {
		return err
	}
	return r.ReadTensorAt(name, offset, dst)
}

func (s *Index) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	var err error
	for name, r := range s.shards {
		err = errors.Join(err, r.Close())
		delete(s.shards, name)
	}
	return err
}
