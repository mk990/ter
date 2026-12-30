package audio

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// StreamWAV delivers one second of mono 16 kHz samples at a time.
func StreamWAV(path string, emit func([]float32) error) error {
	if path == "-" {
		return streamWAV(os.Stdin, emit)
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return streamWAV(f, emit)
}

func WAVSamples(b []byte) ([]float32, error) {
	var samples []float32
	err := streamWAV(bytes.NewReader(b), func(block []float32) error { samples = append(samples, block...); return nil })
	return samples, err
}

func streamWAV(r io.Reader, emit func([]float32) error) error {
	var h [16]byte
	if _, err := io.ReadFull(r, h[:12]); err != nil || string(h[:4]) != "RIFF" || string(h[8:12]) != "WAVE" {
		return fmt.Errorf("expected a WAV recording")
	}
	var ch, rate int
	for {
		if _, err := io.ReadFull(r, h[:8]); err != nil {
			return fmt.Errorf("missing WAV data: %w", err)
		}
		size := int64(binary.LittleEndian.Uint32(h[4:]))
		skip := size + size%2
		switch string(h[:4]) {
		case "fmt ":
			if size < 16 {
				return fmt.Errorf("invalid WAV format")
			}
			if _, err := io.ReadFull(r, h[:]); err != nil {
				return err
			}
			skip -= 16
			if binary.LittleEndian.Uint16(h[:]) != 1 || binary.LittleEndian.Uint16(h[14:]) != 16 {
				return fmt.Errorf("expected 16-bit PCM WAV")
			}
			ch, rate = int(binary.LittleEndian.Uint16(h[2:])), int(binary.LittleEndian.Uint32(h[4:]))
			if ch < 1 || ch > 2 || rate < 8000 || rate > 96000 {
				return fmt.Errorf("expected mono or stereo WAV at 8–96 kHz")
			}
		case "data":
			if rate == 0 {
				return fmt.Errorf("missing WAV format")
			}
			// Piped WAVs may use the unknown-length RIFF sentinel.
			unknown := size == 0xffffffff
			stride := 2 * ch
			buf := make([]byte, rate*stride)
			var total int64
			for unknown || size > 0 {
				block := buf
				if !unknown && size < int64(len(block)) {
					block = block[:size]
				}
				n, err := io.ReadFull(r, block)
				if err != nil && (!unknown || (err != io.EOF && err != io.ErrUnexpectedEOF)) {
					return fmt.Errorf("truncated WAV: %w", err)
				}
				if n%stride != 0 {
					return fmt.Errorf("incomplete PCM frame")
				}
				if n > 0 {
					total += int64(n)
					if e := emit(convertPCM(block[:n], ch, rate)); e != nil {
						return e
					}
					size -= int64(n)
				}
				if err != nil {
					break
				}
			}
			if total < int64(rate*stride/5) {
				return fmt.Errorf("use a clip of at least 0.2 seconds")
			}
			return nil
		}
		if _, err := io.CopyN(io.Discard, r, skip); err != nil {
			return fmt.Errorf("truncated WAV header: %w", err)
		}
	}
}

func convertPCM(data []byte, ch, rate int) []float32 {
	x := make([]float32, len(data)/(2*ch))
	for i := range x {
		for c := 0; c < ch; c++ {
			x[i] += float32(int16(binary.LittleEndian.Uint16(data[2*(ch*i+c):]))) / (32768 * float32(ch))
		}
	}
	if rate == 16000 {
		return x
	}
	y := make([]float32, int(int64(len(x))*16000/int64(rate)))
	for i := range y {
		pos := float64(i) * float64(rate) / 16000
		j := int(pos)
		next := j + 1
		if next >= len(x) {
			next = j
		}
		y[i] = x[j] + float32(pos-float64(j))*(x[next]-x[j])
	}
	return y
}
