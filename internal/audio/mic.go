package audio

import (
	"fmt"
	"math"
	"os"
)

func announceRecording(seconds int) {
	fmt.Fprintf(os.Stderr, "Recording until a pause (up to %d seconds)…\n", seconds)
}

func normalizeMic(pcm []int16) ([]float32, error) {
	fmt.Fprintln(os.Stderr, "Recording finished.")
	if len(pcm) < 3200 {
		return nil, fmt.Errorf("too few microphone samples")
	}
	x := make([]float32, len(pcm))
	silent := true
	for i, v := range pcm {
		x[i] = float32(v) / 32768
		if v != 0 {
			silent = false
		}
	}
	if silent {
		return nil, fmt.Errorf("silent microphone. Check the default input device, level and microphone permissions")
	}
	return x, nil
}

var ErrNoVoice = fmt.Errorf("no speech detected. Check the input level or try again")

// Inspect 20 ms windows with a slowly adapting background energy estimate.
// Keep 200 ms of pre-roll and allow pauses shorter than 800 ms.
type endpoint struct {
	offset, start, active, quiet int
	noise                        float64
}

func (v *endpoint) feed(pcm []int16) bool {
	for v.offset+320 <= len(pcm) {
		row := pcm[v.offset : v.offset+320]
		var sum, sq float64
		for _, s := range row {
			f := float64(s)
			sum += f
			sq += f * f
		}
		energy := sq/320 - (sum/320)*(sum/320)
		threshold := math.Max(120*120, v.noise*6)
		if energy > threshold {
			v.active++
			v.quiet = 0
			if v.active == 4 {
				v.start = v.offset - 3*320 - 3200
				if v.start < 0 {
					v.start = 0
				}
			}
		} else {
			if v.active < 4 {
				v.active = 0
				v.noise = .93*v.noise + .07*energy
			} else {
				v.quiet++
			}
		}
		v.offset += 320
		if v.quiet >= 40 {
			return true
		}
	}
	return false
}

func (v *endpoint) finish(pcm []int16) ([]float32, error) {
	if v.active < 4 {
		return nil, ErrNoVoice
	}
	end := len(pcm)
	if v.quiet > 10 {
		end = v.offset - (v.quiet-10)*320
	}
	return normalizeMic(pcm[v.start:end])
}
