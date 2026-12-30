package translate

import (
	"fmt"
	"path/filepath"

	"github.com/mk990/ter/internal/language"
)

// Session shares the core weights between lazily loaded language directions.
type Session struct {
	dir         string
	beam        int
	core        weights
	translation map[string]*model
}

func New(dir string, beam int) *Session {
	return &Session{dir: dir, beam: beam, translation: map[string]*model{}}
}

func (e *Session) Translate(line, src string) (string, error) {
	if e.core == nil {
		w := weights{}
		if _, err := w.load(filepath.Join(e.dir, "core.ttpack"), ""); err != nil {
			return "", fmt.Errorf("%w (run ter -setup)", err)
		}
		e.core = w
	}
	if e.translation[src] == nil {
		m, err := loadDirection(e.dir, src, language.Opposite(src), e.core, e.translation[language.Opposite(src)])
		if err != nil {
			return "", fmt.Errorf("%w (run ter -setup)", err)
		}
		e.translation[src] = m
	}
	return e.translation[src].search(line, e.beam)
}
