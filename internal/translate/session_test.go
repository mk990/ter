package translate

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mk990/ter/internal/language"
)

func TestSessionCache(t *testing.T) {
	base, err := os.UserCacheDir()
	if err != nil {
		t.Skip(err)
	}
	dir := filepath.Join(base, "ter", "tinytranslate")
	if _, err := os.Stat(filepath.Join(dir, "core.ttpack")); err != nil {
		t.Skip(err)
	}
	e := New(dir, 3)
	s, err := e.Translate("Please hold on while I check your account information.", "en")
	if err != nil || !language.Persian(s) || strings.Count(s, "بررسی") != 1 {
		t.Fatal(s, err)
	}
	first := e.translation["en"]
	if _, err = e.Translate("سلام", "fa"); err != nil {
		t.Fatal(err)
	}
	if _, err = e.Translate("Hello", "en"); err != nil {
		t.Fatal(err)
	}
	if first != e.translation["en"] {
		t.Fatal("lost cached direction")
	}
	if &first.w["in.token_emb"][0] != &e.translation["fa"].w["out.token_emb"][0] {
		t.Fatal("copied English embedding matrix")
	}
	for key, w := range e.core {
		if &w[0] != &e.translation["fa"].w[key][0] {
			t.Fatal("copied core")
		}
		break
	}
}
