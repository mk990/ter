package audio

import (
	"testing"
)

func TestEndpoint(t *testing.T) {
	var v endpoint
	samples := make([]int16, 16000*4)
	for i := 8000; i < 24000; i += 2 {
		samples[i] = 4000
	}
	for n := 1600; n <= len(samples); n += 1600 {
		if v.feed(samples[:n]) {
			if n != 36800 {
				t.Fatalf("unexpected end %d", n)
			}
			x, err := v.finish(samples[:n])
			if err != nil || len(x) != 22400 {
				t.Fatal(len(x), err)
			}
			return
		}
	}
	t.Fatal("missed pause")
}

func TestNoVoice(t *testing.T) {
	var v endpoint
	x := make([]int16, 16000)
	x[100] = 32767
	if v.feed(x) {
		t.Fatal("single click triggered detector")
	}
	if _, err := v.finish(x); err != ErrNoVoice {
		t.Fatal(err)
	}
}

func TestMicPCM(t *testing.T) {
	pcm := make([]int16, 16000)
	if _, e := normalizeMic(pcm); e == nil {
		t.Fatal("accepted silence")
	}
	pcm[0], pcm[1] = -32768, 16384
	x, e := normalizeMic(pcm)
	if e != nil || x[0] != -1 || x[1] != .5 {
		t.Fatal(e)
	}
}
