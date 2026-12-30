package audio

import (
	"context"
	"fmt"
	"sync"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

// AudioStreamBasicDescription and the leading fields of AudioQueueBuffer.
type pcmFormat struct {
	rate                                                                           float64
	format, flags, packetBytes, packetFrames, frameBytes, channels, bits, reserved uint32
}

type queueBuffer struct {
	capacity uint32
	data     *int16
	size     uint32
}

type audioQueue struct {
	create   func(*pcmFormat, uintptr, uintptr, uintptr, uintptr, uint32, *uintptr) int32
	allocate func(uintptr, uint32, **queueBuffer) int32
	enqueue  func(uintptr, *queueBuffer, uint32, uintptr) int32
	start    func(uintptr, uintptr) int32
	dispose  func(uintptr, bool) int32
}

func openQueue() (q audioQueue, err error) {
	h, e := purego.Dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", purego.RTLD_NOW)
	if e != nil {
		return q, e
	}
	for name, target := range map[string]any{"NewInput": &q.create, "AllocateBuffer": &q.allocate, "EnqueueBuffer": &q.enqueue, "Start": &q.start, "Dispose": &q.dispose} {
		ptr, e := purego.Dlsym(h, "AudioQueue"+name)
		if e != nil {
			return q, e
		}
		purego.RegisterFunc(target, ptr)
	}
	return q, nil
}

var inputQueues sync.Map
var inputCallback = purego.NewCallback(func(_ uintptr, handle uintptr, b *queueBuffer, _ uintptr, _ uint32, _ uintptr) {
	if v, ok := inputQueues.Load(handle); ok {
		select {
		case v.(chan *queueBuffer) <- b:
		default:
		}
	}
})
var queueOnce sync.Once
var systemQueue audioQueue
var queueError error

func capture(ctx context.Context, emit func([]int16) error) error {
	queueOnce.Do(func() { systemQueue, queueError = openQueue() })
	q, e := systemQueue, queueError
	if e != nil {
		return e
	}
	return q.capture(ctx, emit)
}

func (q audioQueue) capture(ctx context.Context, emit func([]int16) error) error {
	const samples = 1600
	// Reuse a one-second ring of buffers. The callback runs on Core Audio's thread
	// and hands off pointers that remain valid until synchronous disposal.
	const count = 10
	ready := make(chan *queueBuffer, count)
	format := pcmFormat{rate: 16000, format: 0x6c70636d, flags: 12, packetBytes: 2, packetFrames: 1, frameBytes: 2, channels: 1, bits: 16}
	var handle uintptr
	failure := func(code int32) error {
		return fmt.Errorf("macOS audio input failed (%d). Check your input device and microphone permission for this terminal", code)
	}
	if code := q.create(&format, inputCallback, 0, 0, 0, 0, &handle); code != 0 {
		return failure(code)
	}
	inputQueues.Store(handle, ready)
	defer inputQueues.Delete(handle)
	defer q.dispose(handle, true)
	for i := 0; i < count; i++ {
		var b *queueBuffer
		if code := q.allocate(handle, 2*samples, &b); code != 0 {
			return failure(code)
		}
		if code := q.enqueue(handle, b, 0, 0); code != 0 {
			return failure(code)
		}
	}
	if code := q.start(handle, 0); code != 0 {
		return failure(code)
	}
	timeout := time.NewTicker(time.Second)
	defer timeout.Stop()
	last := time.Now()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-timeout.C:
			if time.Since(last) > 3*time.Second {
				return fmt.Errorf("microphone timed out. Check macOS microphone permissions")
			}
		case b := <-ready:
			last = time.Now()
			if b == nil || b.data == nil || b.size == 0 || b.size > b.capacity || b.size > samples*2 || b.size%2 != 0 {
				return fmt.Errorf("invalid microphone buffer")
			}
			if err := emit(unsafe.Slice(b.data, int(b.size/2))); err != nil {
				return err
			}
			if code := q.enqueue(handle, b, 0, 0); code != 0 {
				return failure(code)
			}
		}
	}
}
