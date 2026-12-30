package cli

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/mk990/ter/internal/asr"
	"github.com/mk990/ter/internal/language"
	"github.com/mk990/ter/internal/models"
)

type speechSession struct {
	dir        string
	speech     map[string]*asr.Recognizer
	lid        *language.Detector
	checkedLID bool
}

func (e *speechSession) recognizer(lang string) (*asr.Recognizer, error) {
	if m := e.speech[lang]; m != nil {
		return m, nil
	}
	b, err := models.Read(filepath.Join(e.dir, models.SpeechFiles[lang]))
	if err != nil {
		return nil, fmt.Errorf("%w (run ter -setup-asr)", err)
	}
	m, err := asr.Parse(b, lang)
	if err != nil {
		return nil, err
	}
	e.speech[lang] = m
	return m, nil
}

func (e *speechSession) loadDetector() error {
	if e.checkedLID {
		return nil
	}
	b, err := models.Read(filepath.Join(e.dir, "tinylid.bin"))
	if os.IsNotExist(err) {
		fmt.Fprintln(os.Stderr, "ter: TinyLID unavailable, detecting language from the bilingual transcript. Run ter -setup-asr to install TinyLID.")
	} else if err != nil {
		return err
	} else {
		e.lid, err = language.Parse(b)
		if err != nil {
			return err
		}
	}
	e.checkedLID = true
	return nil
}

func (e *speechSession) transcribe(x []float32, lang string) (string, string, error) {
	if lang == "" {
		if err := e.loadDetector(); err != nil {
			return "", "", err
		}
		if e.lid != nil {
			lang = e.lid.Detect(x)
		} else {
			// The Persian model includes English tokens. If Latin text dominates,
			// re-decode using the dedicated English model.
			m, err := e.recognizer("fa")
			if err != nil {
				return "", "", err
			}
			text, err := m.Transcribe(x)
			if err != nil {
				return "", "", err
			}
			lang = language.Script(text)
			if lang == "fa" {
				return text, lang, nil
			}
		}
	}
	m, err := e.recognizer(lang)
	if err != nil {
		return "", "", err
	}
	text, err := m.Transcribe(x)
	return text, lang, err
}
