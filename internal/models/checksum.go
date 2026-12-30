package models

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/mk990/ter/internal/language"
)

// SHA-256 of the uncompressed model versions tested with this release.
var pinned = map[string]string{
	"core.ttpack":   "2cc9aa2b5a71791b7abc46d939a826d4b9138fbefb9d4973a119be2f41370c9a",
	"en-ru-uk.tzf":  "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
	"en.ttpack":     "66ab41e23f772ad1ef1215c373d822c4066f79dbf778d64371a3cfb05c2e96e7",
	"en_in.ttpack":  "b30be5c10c32ccf21616d0eabb28e008ea3539e1d3b98421f195008776bd211b",
	"en_out.ttpack": "705733907fa68270a3f83ee4c8308050eafd3c6c4b67d08819111dba028c0168",
	"fa.ttpack":     "f1380a167586292797fd0189ca7b103f8431462a70005603355b575b8a5c503b",
	"fa.tzf":        "a80a02ad9ebf8d07b44ab748f7117a76406dab060b4db24d919095e4aab18d8e",
	"fa_in.ttpack":  "5bf0b3eccddc5a75ebbc35cb1c071896b44a96b2342f087db6ca5a97fd2c5501",
	"fa_out.ttpack": "0706707824b1297e8a6459d79c4340a59437a82f0eba7464bb1e6d53365963c6",
}

func checksum(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

func expected(path string) (string, error) {
	name := filepath.Base(path)
	if hash, ok := pinned[name]; ok {
		return hash, nil
	}
	if name != "tinylid.bin" {
		return "", fmt.Errorf("unknown model %q", name)
	}
	data, err := os.ReadFile(path + ".sha256")
	if os.IsNotExist(err) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	hash := strings.TrimSpace(string(data))
	if len(hash) != 64 {
		return "", fmt.Errorf("invalid checksum file for %s", path)
	}
	return hash, nil
}

// Read never contacts the network. Setup is the only operation allowed to repair files.
func Read(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	want, err := expected(path)
	if err != nil {
		return nil, err
	}
	if want != "" && checksum(b) != want {
		return nil, fmt.Errorf("SHA-256 mismatch for %s. Rerun setup to repair the cache", path)
	}
	return b, nil
}

// TinyLID has no bundled digest. Pin the first structurally valid copy locally.
func trustFirstLID(path string, b []byte) error {
	if _, err := language.Parse(b); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), "checksum-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.WriteString(checksum(b) + "\n")
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path+".sha256")
}
