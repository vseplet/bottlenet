package inkling2

import "sync"

// ExpertCache maintains a bounded set of pinned outer-layer experts selected
// by cumulative exponential moving average (EMA) activation frequency,
// adopting already-streamed buffers with zero double disk reads.
type ExpertCache struct {
	mu     sync.Mutex
	budget int64
	used   int64
	freq   [][]float64 // [numLayers][numExperts]
	pinned map[expertKey]*ExpertPair
	ticks  int
}

type expertKey struct {
	phys int
	id   int
}

type StreamedExpert struct {
	ID          int
	W13RawBuf   *SharedBuf
	W13ScaleBuf *SharedBuf
	W2RawBuf    *SharedBuf
	W2ScaleBuf  *SharedBuf
}

func NewExpertCache(numLayers, numExperts int, budgetBytes int64) *ExpertCache {
	freq := make([][]float64, numLayers)
	for i := range freq {
		freq[i] = make([]float64, numExperts)
	}
	return &ExpertCache{
		budget: budgetBytes,
		freq:   freq,
		pinned: make(map[expertKey]*ExpertPair),
	}
}

// RecordWithData updates cumulative EMA frequencies and promotes already-streamed
// experts into pinned RAM with ZERO extra disk I/O.
func (ec *ExpertCache) RecordWithData(phys int, ids []int, experts []*ExpertPair, streamed []StreamedExpert, weight float64) {
	if ec == nil || ec.budget <= 0 {
		return
	}
	ec.mu.Lock()
	defer ec.mu.Unlock()

	ec.ticks++
	// Decay every 4096 outer-layer calls (~340 tokens) so Zipf statistics accumulate cleanly.
	if ec.ticks%4096 == 0 {
		for l := range ec.freq {
			for e := range ec.freq[l] {
				ec.freq[l][e] *= 0.90
			}
		}
	}
	for _, id := range ids {
		ec.freq[phys][id] += weight
	}

	for _, se := range streamed {
		if se.W13RawBuf == nil || se.W2RawBuf == nil {
			continue
		}
		adopted := false
		k := expertKey{phys, se.ID}
		if _, ok := ec.pinned[k]; !ok {
			ep := experts[se.ID]
			need := ep.W13.Bytes() + ep.W2.Bytes()
			if need <= ec.budget {
				if ec.used+need <= ec.budget {
					ep.W13.PinWithData(se.W13RawBuf, se.W13ScaleBuf)
					ep.W2.PinWithData(se.W2RawBuf, se.W2ScaleBuf)
					ec.pinned[k] = ep
					ec.used += need
					adopted = true
				} else {
					var victims []expertKey
					var freedTotal int64
					maxVictimFreq := 0.0
					// Pick coldest experts until enough budget is freed for `need`.
					for ec.used-freedTotal+need > ec.budget {
						var coldKey expertKey
						var coldEP *ExpertPair
						coldFreq := 1e30
						for pk, pep := range ec.pinned {
							if _, isV := ec.pinned[pk]; !isV {
								continue
							}
							skip := false
							for _, vk := range victims {
								if vk == pk {
									skip = true
									break
								}
							}
							if skip {
								continue
							}
							if ec.freq[pk.phys][pk.id] < coldFreq {
								coldFreq = ec.freq[pk.phys][pk.id]
								coldKey = pk
								coldEP = pep
							}
						}
						if coldEP == nil {
							break
						}
						if coldFreq > maxVictimFreq {
							maxVictimFreq = coldFreq
						}
						victims = append(victims, coldKey)
						freedTotal += coldEP.W13.Bytes() + coldEP.W2.Bytes()
					}
					if ec.used-freedTotal+need <= ec.budget && len(victims) > 0 &&
						ec.freq[phys][se.ID] >= maxVictimFreq*1.25 && ec.freq[phys][se.ID] >= 2.0*weight {
						for _, vk := range victims {
							pep := ec.pinned[vk]
							pep.W13.Unpin()
							pep.W2.Unpin()
							delete(ec.pinned, vk)
						}
						ec.used -= freedTotal
						ep.W13.PinWithData(se.W13RawBuf, se.W13ScaleBuf)
						ep.W2.PinWithData(se.W2RawBuf, se.W2ScaleBuf)
						ec.pinned[k] = ep
						ec.used += need
						adopted = true
					}
				}
			}
		}
		if !adopted {
			putReadBuf(se.W13RawBuf)
			putReadBuf(se.W13ScaleBuf)
			putReadBuf(se.W2RawBuf)
			putReadBuf(se.W2ScaleBuf)
		}
	}
}
