package audio

import (
	"context"
	"errors"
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

// The device backend owns the PCM buffers. Consume each block before returning.
type captureFunc func(context.Context, func([]int16) error) error

var stopCapture = errors.New("recording complete")

func Record(seconds int) ([]float32, error) { return recordClip(seconds, capture) }
func recordClip(seconds int, source captureFunc) ([]float32, error) {
	var vad endpoint
	pcm := make([]int16, 0, sampleRate*seconds)
	announceRecording(seconds)
	err := source(context.Background(), func(block []int16) error {
		left := sampleRate*seconds - len(pcm)
		if len(block) > left {
			block = block[:left]
		}
		pcm = append(pcm, block...)
		if vad.feed(pcm) || len(pcm) >= sampleRate*seconds {
			return stopCapture
		}
		return nil
	})
	if err != nil && err != stopCapture {
		return nil, err
	}
	return vad.finish(pcm)
}

// StreamMic stops at the requested limit or when the caller cancels.
func StreamMic(ctx context.Context, seconds int, emit func([]float32) error) error {
	remaining := seconds * sampleRate
	fmt.Fprintln(os.Stderr, "Recording… Press Ctrl+C to finish.")
	err := capture(ctx, func(block []int16) error {
		if seconds > 0 && len(block) > remaining {
			block = block[:remaining]
		}
		x := make([]float32, len(block))
		for i, v := range block {
			x[i] = float32(v) / 32768
		}
		if e := emit(x); e != nil {
			return e
		}
		if seconds > 0 {
			remaining -= len(block)
			if remaining == 0 {
				return stopCapture
			}
		}
		return nil
	})
	if err == stopCapture || err == context.Canceled {
		return nil
	}
	return err
}
