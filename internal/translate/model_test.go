package translate

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mk990/ter/internal/tensor"
)

func TestByteFallback(t *testing.T) {
	v := vocabulary{ids: map[string]int{"▁": 0}, scores: tensor.Vector{-1}, words: []string{"▁"}, longest: 4}
	ids := v.encode("\u200c🙂")
	var b strings.Builder
	for _, id := range ids[1 : len(ids)-1] {
		b.WriteString(v.piece(id))
	}
	if b.String() != "▁\u200c🙂" {
		t.Fatalf("decoded %q", b.String())
	}
}

func TestTranslation(t *testing.T) {
	dir := os.Getenv("TER_MODELS")
	if dir == "" {
		d, err := os.UserCacheDir()
		if err != nil {
			t.Skip(err)
		}
		dir = filepath.Join(d, "ter", "tinytranslate")
		if _, err = os.Stat(filepath.Join(dir, "core.ttpack")); os.IsNotExist(err) {
			t.Skip("no cached model packs")
		}
	}
	for _, tc := range []struct{ src, dst, input, want string }{{"en", "fa", "Hello", "سلام"}, {"fa", "en", "سلام", "Hello"}} {
		m, e := openModel(dir, tc.src, tc.dst)
		if e != nil {
			t.Fatal(e)
		}
		got, e := m.translate(tc.input)
		if e != nil || got != tc.want {
			t.Errorf("%s: got %q, %v", tc.input, got, e)
		}
	}
}

func TestByteContinuations(t *testing.T) {
	ids := []int{1}
	for _, b := range []byte("‌🙂") {
		logits := make(tensor.Vector, 500)
		maskInvalidBytes(logits, ids)
		if logits[byteBase+int(b)] != 0 {
			t.Fatalf("blocked %x", b)
		}
		if b&0xc0 == 0x80 && logits[2] == 0 {
			t.Fatal("allowed EOS inside rune")
		}
		ids = append(ids, byteBase+int(b))
	}
	logits := make(tensor.Vector, 500)
	maskInvalidBytes(logits, ids)
	if logits[2] != 0 || logits[byteBase+128] == 0 {
		t.Fatal("invalid transition after complete rune")
	}
}

func TestLongTechnicalTranslation(t *testing.T) {
	dir := os.Getenv("TER_MODELS")
	if dir == "" {
		base, err := os.UserCacheDir()
		if err != nil {
			t.Skip(err)
		}
		dir = filepath.Join(base, "ter", "tinytranslate")
		if _, err := os.Stat(filepath.Join(dir, "core.ttpack")); os.IsNotExist(err) {
			t.Skip("no cached model packs")
		}
	}
	m, err := openModel(dir, "en", "fa")
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.translate("tinyasr is a lightweight speech recognition library and collection of quantized INT4 Zipformer models bringing competitive, multilingual ASR accuracy at a tiny download size (~30–38 MiB per model) for 75 languages to every device — mobile, desktop, and browser (WebAssembly).")
	if err != nil {
		t.Fatal(err)
	}
	for _, word := range []string{"تشخیص گفتار", "INT4", "WebAssembly", "مرورگر"} {
		if !strings.Contains(got, word) {
			t.Errorf("missing %q in %s", word, got)
		}
	}
	if strings.Contains(got, "�") || strings.Count(got, "حافظه") > 1 {
		t.Errorf("corrupt translation: %s", got)
	}
}
