package audio

import (
	"bytes"
	"encoding/binary"
	"io"
	"testing"
)

func TestLongWAV(t *testing.T) {
	const rate = 16000
	var h bytes.Buffer
	h.WriteString("RIFF")
	binary.Write(&h, binary.LittleEndian, uint32(36+rate*2*25))
	h.WriteString("WAVEfmt ")
	binary.Write(&h, binary.LittleEndian, uint32(16))
	binary.Write(&h, binary.LittleEndian, []uint16{1, 1})
	binary.Write(&h, binary.LittleEndian, []uint32{rate, rate * 2})
	binary.Write(&h, binary.LittleEndian, []uint16{2, 16})
	h.WriteString("data")
	binary.Write(&h, binary.LittleEndian, uint32(rate*2*25))
	data := bytes.Repeat([]byte{0, 32}, rate*25)
	for _, unknown := range []bool{false, true} {
		if unknown {
			binary.LittleEndian.PutUint32(h.Bytes()[40:], 0xffffffff)
		}
		count, total := 0, 0
		s := Segmenter{Emit: func(x []float32, partial bool) error {
			if partial || len(x) > 12*rate {
				t.Fatalf("bad segment %d", len(x))
			}
			count++
			total += len(x)
			return nil
		}}
		err := streamWAV(io.MultiReader(bytes.NewReader(h.Bytes()), bytes.NewReader(data)), func(b []float32) error {
			if len(b) > rate {
				t.Fatal("unbounded block")
			}
			return s.Push(b)
		})
		if err != nil {
			t.Fatal(err)
		}
		if err = s.Flush(); err != nil {
			t.Fatal(err)
		}
		if total != rate*25 || count != 3 {
			t.Fatalf("%d samples in %d segments", total, count)
		}
	}
}

func TestPauseAndSilence(t *testing.T) {
	n := 0
	s := Segmenter{Emit: func(x []float32, partial bool) error { n++; return nil }}
	voice := make([]float32, sampleRate)
	for i := range voice {
		voice[i] = .1
	}
	for i := 0; i < 50; i++ {
		if i == 4 || i == 20 {
			if err := s.Push(voice); err != nil {
				t.Fatal(err)
			}
		}
		if err := s.Push(make([]float32, sampleRate)); err != nil {
			t.Fatal(err)
		}
		if len(s.pending) > sampleRate {
			t.Fatal("silence accumulated")
		}
	}
	if err := s.Flush(); err != nil || n != 2 {
		t.Fatal(n, err)
	}
}
