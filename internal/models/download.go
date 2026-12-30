package models

import (
	"bufio"
	"bytes"
	"compress/gzip"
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
	if info, err := os.Stat(path); err == nil && info.Size() > 0 {
		return nil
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
	n, err := io.Copy(f, data)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if n < 1024 || strings.Contains(res.Header.Get("Content-Type"), "text/html") {
		return fmt.Errorf("invalid download for %s", name)
	}
	return os.Rename(f.Name(), path)
}

var SpeechFiles = map[string]string{"en": "en-ru-uk.tzf", "fa": "fa.tzf"}
