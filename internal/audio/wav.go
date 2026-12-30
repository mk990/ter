package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// WAV input is normalized to mono at 16 kHz. Bound the full-context attention matrix.
func ReadWAV(path string) ([]float32, error) {
	var r io.Reader = os.Stdin
	if path != "-" {
		f, e := os.Open(path)
		if e != nil {
			return nil, e
		}
		defer f.Close()
		r = f
	}
	b, e := io.ReadAll(io.LimitReader(r, 16<<20))
	if e != nil {
		return nil, e
	}
	return WAVSamples(b)
}

func WAVSamples(b []byte) ([]float32, error) {
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, fmt.Errorf("expected a WAV recording")
	}
	var format, data []byte
	for b = b[12:]; len(b) >= 8; {
		n := int(binary.LittleEndian.Uint32(b[4:]))
		if n < 0 || n > len(b)-8 {
			return nil, fmt.Errorf("truncated or oversized WAV")
		}
		switch string(b[:4]) {
		case "fmt ":
			format = b[8 : 8+n]
		case "data":
			data = b[8 : 8+n]
		}
		b = b[8+n:]
		if n%2 != 0 && len(b) > 0 {
			b = b[1:]
		}
	}
	if len(format) < 16 || binary.LittleEndian.Uint16(format) != 1 || binary.LittleEndian.Uint16(format[14:]) != 16 {
		return nil, fmt.Errorf("expected 16-bit PCM WAV")
	}
	ch, rate := int(binary.LittleEndian.Uint16(format[2:])), int(binary.LittleEndian.Uint32(format[4:]))
	if ch < 1 || ch > 2 || rate < 8000 || rate > 96000 || len(data)%(2*ch) != 0 {
		return nil, fmt.Errorf("expected mono or stereo WAV at 8–96 kHz")
	}
	n := len(data) / (2 * ch)
	if n < rate/5 || n > 15*rate {
		return nil, fmt.Errorf("use a clip between 0.2 and 15 seconds")
	}
	x := make([]float32, n)
	for i := range x {
		for c := 0; c < ch; c++ {
			x[i] += float32(int16(binary.LittleEndian.Uint16(data[2*(ch*i+c):]))) / (32768 * float32(ch))
		}
	}
	if rate == 16000 {
		return x, nil
	}
	y := make([]float32, int(int64(n)*16000/int64(rate)))
	for i := range y {
		pos := float64(i) * float64(rate) / 16000
		j := int(pos)
		next := j + 1
		if next >= n {
			next = j
		}
		y[i] = x[j] + float32(pos-float64(j))*(x[next]-x[j])
	}
	return y, nil
}
