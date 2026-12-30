package models

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func Fetch(dir, name string) error {
	path := filepath.Join(dir, name)
	want, err := expected(path)
	if err != nil {
		return err
	}
	if cached, e := os.ReadFile(path); e == nil {
		if want != "" && checksum(cached) == want {
			return nil
		}
		if want == "" && trustFirstLID(path, cached) == nil {
			return nil
		}
		fmt.Fprintln(os.Stderr, "ter: repairing", name)
	} else if !os.IsNotExist(e) {
		return e
	}
	fmt.Fprintln(os.Stderr, "ter: downloading", name)
	client := http.Client{Timeout: 3 * time.Minute}
	project := "tinytranslate"
	if strings.HasSuffix(name, ".tzf") || name == "tinylid.bin" {
		project = "tinyasr"
	}
	url := "https://dkaraush.github.io/" + project + "/models/" + name
	res, err := client.Get(url + ".gz")
	if err == nil && res.StatusCode == 404 {
		res.Body.Close()
		res, err = client.Get(url)
	}
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return fmt.Errorf("%s: %s", name, res.Status)
	}
	f, err := os.CreateTemp(dir, "download-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	buf := bufio.NewReader(res.Body)
	var data io.Reader = buf
	if magic, _ := buf.Peek(2); bytes.Equal(magic, []byte{0x1f, 0x8b}) {
		gz, e := gzip.NewReader(buf)
		if e != nil {
			f.Close()
			return e
		}
		defer gz.Close()
		data = gz
	}
	hash := sha256.New()
	const maxSize = 128 << 20
	n, err := io.Copy(io.MultiWriter(f, hash), io.LimitReader(data, maxSize+1))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if n > maxSize || n < 1024 || strings.Contains(res.Header.Get("Content-Type"), "text/html") {
		return fmt.Errorf("invalid download for %s", name)
	}
	if want != "" {
		if fmt.Sprintf("%x", hash.Sum(nil)) != want {
			return fmt.Errorf("SHA-256 mismatch for downloaded %s; existing file preserved", name)
		}
	} else {
		data, err := os.ReadFile(f.Name())
		if err != nil {
			return err
		}
		if err = trustFirstLID(path, data); err != nil {
			return fmt.Errorf("invalid TinyLID download: %w", err)
		}
	}
	return os.Rename(f.Name(), path)
}

var SpeechFiles = map[string]string{"en": "en-ru-uk.tzf", "fa": "fa.tzf"}
