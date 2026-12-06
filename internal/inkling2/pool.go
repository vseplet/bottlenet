package inkling2

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// workerPool avoids spawning thousands of goroutines per token.
type workerPool struct {
	n    int
	jobs chan func()
}

var globalPool = newWorkerPool(runtime.GOMAXPROCS(0))

func newWorkerPool(n int) *workerPool {
	if n < 1 {
		n = 1
	}
	p := &workerPool{
		n:    n,
		jobs: make(chan func(), n*4),
	}
	for i := 0; i < n; i++ {
		go func() {
			for fn := range p.jobs {
				fn()
			}
		}()
	}
	return p
}

// parallelChunks runs fn(first, end) over [0, total) in chunks of size chunk
// using up to maxWorkers workers (including the calling goroutine).
func (p *workerPool) parallelChunks(total, chunk, maxWorkers int, fn func(first, end int)) {
	if total <= 0 {
		return
	}
	if maxWorkers <= 1 || total <= chunk {
		fn(0, total)
		return
	}
	workers := min(p.n, maxWorkers, (total+chunk-1)/chunk)
	if workers <= 1 {
		fn(0, total)
		return
	}
	var next atomic.Int64
	run := func() {
		for {
			first := int(next.Add(int64(chunk))) - chunk
			if first >= total {
				return
			}
			end := min(total, first+chunk)
			fn(first, end)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		p.jobs <- func() {
			defer wg.Done()
			run()
		}
	}
	run()
	wg.Wait()
}
