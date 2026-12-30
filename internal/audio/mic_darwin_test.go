package audio

import (
	"testing"

	"github.com/ebitengine/purego"
)

func TestCoreAudio(t *testing.T) {
	if _, err := openQueue(); err != nil {
		t.Fatal(err)
	}
	// Exercise the real callback ABI with simulated buffers, without accessing a microphone.
	var callback func(uintptr, uintptr, *queueBuffer, uintptr, uint32, uintptr)
	var buffers []*queueBuffer
	disposed := false
	q := audioQueue{
		create: func(f *pcmFormat, cb, _, _, _ uintptr, _ uint32, h *uintptr) int32 {
			if f.channels != 1 || f.rate != 16000 || f.bits != 16 {
				t.Fatal(f)
			}
			purego.RegisterFunc(&callback, cb)
			*h = 1
			return 0
		},
		allocate: func(_ uintptr, n uint32, b **queueBuffer) int32 {
			pcm := make([]int16, n/2)
			for j := 0; j < len(pcm); j += 2 {
				pcm[j] = -16384
			}
			*b = &queueBuffer{capacity: n, data: &pcm[0], size: n}
			return 0
		},
		enqueue: func(_ uintptr, b *queueBuffer, _ uint32, _ uintptr) int32 { buffers = append(buffers, b); return 0 },
		start: func(_, _ uintptr) int32 {
			for _, b := range buffers {
				callback(0, 1, b, 0, 0, 0)
			}
			return 0
		},
		dispose: func(_ uintptr, _ bool) int32 { disposed = true; return 0 },
	}
	x, e := recordClip(1, q.capture)
	if e != nil || len(x) != 16000 || x[0] != -.5 || !disposed {
		t.Fatal(len(x), e, disposed)
	}
}
