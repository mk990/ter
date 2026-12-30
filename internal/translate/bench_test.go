package translate

import (
	"os"
	"path/filepath"
	"testing"
)

func BenchmarkTranslate(b *testing.B) {
	dir := os.Getenv("TER_MODELS")
	if dir == "" {
		root, e := os.UserCacheDir()
		if e != nil {
			b.Skip(e)
		}
		dir = filepath.Join(root, "ter", "tinytranslate")
	}
	if _, e := os.Stat(filepath.Join(dir, "core.ttpack")); os.IsNotExist(e) {
		b.Skip("no local models")
	}
	s := New(dir, 3)
	if _, e := s.Translate("Hello", "en"); e != nil {
		b.Fatal(e)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, e := s.Translate("How are you today?", "en"); e != nil {
			b.Fatal(e)
		}
	}
}
