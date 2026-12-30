package audio

import (
	"context"
	"fmt"
	"time"

	"github.com/ebitengine/purego"
)

// Open ALSA's default capture route, including PipeWire/PulseAudio ALSA plugins.
func capture(ctx context.Context, emit func([]int16) error) error {
	lib, err := purego.Dlopen("libasound.so.2", purego.RTLD_NOW)
	if err != nil {
		return fmt.Errorf("install the ALSA runtime (libasound.so.2): %w", err)
	}
	defer purego.Dlclose(lib)
	var open func(*uintptr, string, int32, int32) int32
	var params func(uintptr, int32, int32, uint32, uint32, int32, uint32) int32
	var read func(uintptr, *int16, uintptr) int
	var closePCM func(uintptr) int32
	var describe func(int32) string
	for name, target := range map[string]any{"snd_pcm_open": &open, "snd_pcm_set_params": &params, "snd_pcm_readi": &read, "snd_pcm_close": &closePCM, "snd_strerror": &describe} {
		ptr, e := purego.Dlsym(lib, name)
		if e != nil {
			return e
		}
		purego.RegisterFunc(target, ptr)
	}
	fail := func(code int32) error { return fmt.Errorf("ALSA capture: %s", describe(code)) }
	var pcm uintptr
	// Capture, nonblocking. Signed little-endian 16-bit, interleaved mono.
	if code := open(&pcm, "default", 1, 1); code < 0 {
		return fail(code)
	}
	defer closePCM(pcm)
	if code := params(pcm, 2, 3, 1, 16000, 1, 100000); code < 0 {
		return fail(code)
	}
	samples := make([]int16, 1600)
	last := time.Now()
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if time.Since(last) > 3*time.Second {
			return fmt.Errorf("ALSA microphone timed out")
		}
		n := read(pcm, &samples[0], uintptr(len(samples)))
		switch {
		case n == 0 || n == -11:
			time.Sleep(5 * time.Millisecond)
		case n < 0:
			return fail(int32(n))
		default:
			last = time.Now()
			if e := emit(samples[:n]); e != nil {
				return e
			}
		}
	}
}
