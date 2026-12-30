package cli

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/mk990/ter/internal/audio"
	"github.com/mk990/ter/internal/language"
	"github.com/mk990/ter/internal/terminal"
	"github.com/mk990/ter/internal/translate"
)

type speechOutput struct {
	session              *speechSession
	translator           *translate.Session
	from, to             string
	translateMic, visual bool
	printLine            func(string)
}

func (o speechOutput) process(samples []float32, partial bool) error {
	text, lang, err := o.session.transcribe(samples, o.from)
	if err != nil {
		return err
	}
	if strings.TrimSpace(text) == "" {
		return nil
	}
	if partial {
		if o.visual && language.Persian(text) {
			text = terminal.VisualPersian(text)
		}
		fmt.Fprintln(os.Stderr, "…", text)
		return nil
	}
	target := o.to
	if o.translateMic && target == "" {
		target = language.Opposite(lang)
	}
	if target != "" && target != lang {
		text, err = o.translator.Translate(text, lang)
		if err != nil {
			return err
		}
	}
	o.printLine(text)
	return nil
}

type phrase struct {
	samples []float32
	partial bool
}

// Keep recognition off the capture thread. Only one worker touches the model
// cache. Skip previews under load, never silently drop a completed phrase.
func liveStream(source func(context.Context, func([]float32) error) error, process func([]float32, bool) error) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	jobs := make(chan phrase, 4)
	done := make(chan error, 1)
	go func() {
		for j := range jobs {
			if err := process(j.samples, j.partial); err != nil {
				done <- err
				stop()
				return
			}
		}
		done <- nil
	}()
	seg := audio.Segmenter{Live: true, Emit: func(x []float32, partial bool) error {
		if partial && len(jobs) > 0 {
			return nil
		}
		select {
		case jobs <- phrase{x, partial}:
			return nil
		default:
			if partial {
				return nil
			}
			return fmt.Errorf("speech recognition fell behind microphone input; try -from en or -from fa")
		}
	}}
	err := source(ctx, seg.Push)
	if err == nil {
		err = seg.Flush()
	}
	close(jobs)
	if workerErr := <-done; workerErr != nil {
		return workerErr
	}
	return err
}
