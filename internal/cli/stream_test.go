package cli

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mk990/ter/internal/asr"
	"github.com/mk990/ter/internal/audio"
)

func TestLivePreviewBeforeEnd(t *testing.T) {
	preview := make(chan struct{}, 1)
	finals := 0
	err := liveStream(func(ctx context.Context, send func([]float32) error) error {
		x := make([]float32, 16000)
		for i := range x {
			x[i] = .25
		}
		if e := send(x); e != nil {
			return e
		}
		select {
		case <-preview:
		case <-time.After(3 * time.Second):
			t.Fatal("preview delayed until end")
		}
		return send(make([]float32, 16000))
	}, func(x []float32, partial bool) error {
		if partial {
			preview <- struct{}{}
		} else {
			finals++
		}
		return nil
	})
	if err != nil || finals != 1 {
		t.Fatal(finals, err)
	}
}
func TestLiveWorkerFailure(t *testing.T) {
	failure := errors.New("recognizer failed")
	err := liveStream(func(ctx context.Context, send func([]float32) error) error {
		x := make([]float32, 16000)
		for i := range x {
			x[i] = .5
		}
		if e := send(x); e != nil {
			return e
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(3 * time.Second):
			return errors.New("capture not cancelled")
		}
	}, func([]float32, bool) error { return failure })
	if !errors.Is(err, failure) {
		t.Fatal(err)
	}
}

// Set TER_TEST_WAV to an English speech recording to exercise the real models
// through the same incremental callbacks as the microphone.
func TestLiveWAV(t *testing.T) {
	path := os.Getenv("TER_TEST_WAV")
	if path == "" {
		t.Skip("no speech recording configured")
	}
	dir := os.Getenv("TER_MODELS")
	if dir == "" {
		base, e := os.UserCacheDir()
		if e != nil {
			t.Fatal(e)
		}
		dir = filepath.Join(base, "ter", "tinytranslate")
	}
	session := speechSession{dir: dir, speech: map[string]*asr.Recognizer{}}
	var finals []string
	previews := 0
	err := liveStream(func(ctx context.Context, feed func([]float32) error) error {
		return audio.StreamWAV(path, feed)
	}, func(x []float32, partial bool) error {
		text, _, err := session.transcribe(x, "en")
		if partial {
			previews++
		} else {
			finals = append(finals, text)
		}
		return err
	})
	if err != nil || previews == 0 || len(finals) == 0 || finals[0] == "" {
		t.Fatal(previews, finals, err)
	}
	t.Log(previews, finals)
}
