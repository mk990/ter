package audio

import (
	"context"
	"fmt"
	"path/filepath"
	"runtime"
	"syscall"
	"time"
	"unsafe"
)

// WAVEFORMATEX and WAVEHDR use native pointer alignment.
type waveFormat struct {
	tag, channels        uint16
	rate, bytesPerSecond uint32
	align, bits, extra   uint16
}

type waveHeader struct {
	data           *int16
	size, recorded uint32
	user           uintptr
	flags, loops   uint32
	next, reserved uintptr
}

func capture(ctx context.Context, emit func([]int16) error) error {
	kernel := syscall.NewLazyDLL("kernel32.dll")
	var path [512]uint16
	n, _, err := kernel.NewProc("GetSystemDirectoryW").Call(uintptr(unsafe.Pointer(&path[0])), uintptr(len(path)))
	if n == 0 || n >= uintptr(len(path)) {
		return fmt.Errorf("locating system audio library: %w", err)
	}
	lib := syscall.NewLazyDLL(filepath.Join(syscall.UTF16ToString(path[:n]), "winmm.dll"))
	if e := lib.Load(); e != nil {
		return e
	}
	event, _, err := kernel.NewProc("CreateEventW").Call(0, 0, 0, 0)
	if event == 0 {
		return err
	}
	defer syscall.CloseHandle(syscall.Handle(event))
	check := func(fn string, code uintptr) error {
		if code != 0 {
			return fmt.Errorf("waveIn%s failed (%d). Check your default input device and microphone permissions", fn, code)
		}
		return nil
	}
	var device uintptr
	format := waveFormat{tag: 1, channels: 1, rate: 16000, bytesPerSecond: 32000, align: 2, bits: 16}
	// WAVE_MAPPER selects the default input. CALLBACK_EVENT signals completion.
	code, _, _ := lib.NewProc("waveInOpen").Call(uintptr(unsafe.Pointer(&device)), 0xffffffff, uintptr(unsafe.Pointer(&format)), event, 0, 0x50000)
	if e := check("Open", code); e != nil {
		return e
	}
	defer lib.NewProc("waveInClose").Call(device)
	samples := make([]int16, 16000)
	// Queue 100 ms buffers so the detector can stop capture between buffers.
	headers := make([]waveHeader, 10)
	prepared := 0
	defer func() {
		lib.NewProc("waveInReset").Call(device)
		for i := 0; i < prepared; i++ {
			lib.NewProc("waveInUnprepareHeader").Call(device, uintptr(unsafe.Pointer(&headers[i])), unsafe.Sizeof(headers[i]))
		}
		runtime.KeepAlive(samples)
	}()
	for i := range headers {
		h := &headers[i]
		h.data = &samples[1600*i]
		h.size = 3200
		code, _, _ = lib.NewProc("waveInPrepareHeader").Call(device, uintptr(unsafe.Pointer(h)), unsafe.Sizeof(*h))
		if e := check("PrepareHeader", code); e != nil {
			return e
		}
		prepared++
		code, _, _ = lib.NewProc("waveInAddBuffer").Call(device, uintptr(unsafe.Pointer(h)), unsafe.Sizeof(*h))
		if e := check("AddBuffer", code); e != nil {
			return e
		}
	}
	code, _, _ = lib.NewProc("waveInStart").Call(device)
	if e := check("Start", code); e != nil {
		return e
	}
	for i := 0; ; i = (i + 1) % len(headers) {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		header := &headers[i]
		deadline := time.Now().Add(3 * time.Second)
		for header.flags&1 == 0 {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			result, e := syscall.WaitForSingleObject(syscall.Handle(event), 100)
			if e != nil {
				return e
			}
			if result != 0 && result != 258 || time.Now().After(deadline) {
				return fmt.Errorf("Windows microphone timed out")
			}
		}
		if header.recorded == 0 || header.recorded > header.size || header.recorded%2 != 0 {
			return fmt.Errorf("invalid Windows recording length")
		}
		if e := emit(samples[1600*i : 1600*i+int(header.recorded)/2]); e != nil {
			return e
		}
		header.recorded = 0
		code, _, _ = lib.NewProc("waveInAddBuffer").Call(device, uintptr(unsafe.Pointer(header)), unsafe.Sizeof(*header))
		if e := check("AddBuffer", code); e != nil {
			return e
		}
	}
}
