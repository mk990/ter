package audio

import "math"

const sampleRate = 16000
const frameSize = 320

// Segmenter consumes bounded blocks, emits completed phrases and optional
// provisional snapshots. A snapshot never changes the final phrase boundary.
type Segmenter struct {
	Emit                            func(samples []float32, partial bool) error
	Live                            bool
	pending                         []float32
	scanned, quiet, spoken, preview int
}

func energy(x []float32) float64 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return s / float64(len(x))
}

func (s *Segmenter) Push(block []float32) error {
	s.pending = append(s.pending, block...)
	for len(s.pending)-s.scanned >= frameSize {
		row := s.pending[s.scanned : s.scanned+frameSize]
		s.scanned += frameSize
		if energy(row) < .003*.003 {
			s.quiet++
		} else {
			s.quiet = 0
			s.spoken++
		}
		if s.quiet >= 40 {
			if s.spoken >= 4 {
				if err := s.final(s.scanned - 30*frameSize); err != nil {
					return err
				}
			} else {
				// Retain a little context before the next onset.
				s.discard(s.scanned - 10*frameSize)
			}
			continue
		}
		if s.scanned >= 12*sampleRate {
			// Continuous speech: cut near the quietest 100 ms in the last two seconds.
			cut, minEnergy := s.scanned, math.Inf(1)
			for i := s.scanned - 10*frameSize; i >= 10*sampleRate; i -= frameSize {
				if e := energy(s.pending[i-2*frameSize : i+3*frameSize]); e < minEnergy {
					minEnergy = e
					cut = i
				}
			}
			if err := s.final(cut); err != nil {
				return err
			}
			continue
		}
		if s.Live && s.spoken >= 10 && s.scanned-s.preview >= sampleRate {
			s.preview = s.scanned
			if err := s.Emit(append([]float32(nil), s.pending[:s.scanned]...), true); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *Segmenter) discard(n int) {
	s.pending = s.pending[n:]
	s.scanned, s.quiet, s.spoken, s.preview = 0, 0, 0, 0
}
func (s *Segmenter) final(n int) error {
	phrase := s.pending[:n:n]
	s.discard(n)
	return s.Emit(phrase, false)
}
func (s *Segmenter) Flush() error {
	if len(s.pending) < sampleRate/5 || s.spoken == 0 {
		return nil
	}
	return s.final(len(s.pending))
}
