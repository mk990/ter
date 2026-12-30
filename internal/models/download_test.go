package models

import (
	"bytes"
	"compress/gzip"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"
)

type fixtureTransport func(*http.Request) (*http.Response, error)

func (f fixtureTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// Exercise both model hosts' URL paths without internet access.
func TestModelDownloads(t *testing.T) {
	dir := t.TempDir()
	old := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = old })
	payload := bytes.Repeat([]byte("sample"), 512)
	oldPins := pinned
	t.Cleanup(func() { pinned = oldPins })
	pinned = map[string]string{}
	for _, name := range []string{"core.ttpack", "fa.tzf", "tinylid.bin", "en.ttpack", "fa.ttpack", "en-ru-uk.tzf"} {
		pinned[name] = checksum(payload)
	}
	var packed bytes.Buffer
	gz := gzip.NewWriter(&packed)
	if _, err := gz.Write(payload); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	calls := 0
	http.DefaultTransport = fixtureTransport(func(req *http.Request) (*http.Response, error) {
		calls++
		if req.URL.Host != "dkaraush.github.io" || req.URL.Scheme != "https" {
			t.Fatal(req.URL)
		}
		body := payload
		res := &http.Response{StatusCode: 200, Header: http.Header{}, Request: req}
		switch req.URL.Path {
		case "/tinytranslate/models/core.ttpack.gz":
			body = packed.Bytes()
		case "/tinyasr/models/fa.tzf.gz":
			res.StatusCode = 404
		case "/tinyasr/models/fa.tzf", "/tinyasr/models/tinylid.bin.gz":
		case "/tinytranslate/models/en.ttpack.gz":
			res.Header.Set("Content-Type", "text/html")
		case "/tinytranslate/models/fa.ttpack.gz":
			body = packed.Bytes()[:packed.Len()-5]
		case "/tinyasr/models/en-ru-uk.tzf.gz":
			res.StatusCode = 503
		default:
			t.Fatal(req.URL)
		}
		res.Body = io.NopCloser(bytes.NewReader(body))
		return res, nil
	})
	for _, name := range []string{"core.ttpack", "fa.tzf", "tinylid.bin"} {
		if err := Fetch(dir, name); err != nil {
			t.Fatal(err)
		}
		got, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || !bytes.Equal(got, payload) {
			t.Fatalf("%s: bad data %v", name, err)
		}
		if err = Fetch(dir, name); err != nil {
			t.Fatal(err)
		}
	}
	if calls != 4 {
		t.Fatalf("unexpected HTTP calls %d", calls)
	}
	for _, name := range []string{"en.ttpack", "fa.ttpack", "en-ru-uk.tzf"} {
		if err := Fetch(dir, name); err == nil {
			t.Fatalf("accepted invalid %s", name)
		}
	}
	path := filepath.Join(dir, "fa.tzf")
	if err := os.WriteFile(path, []byte("damaged"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(path); err == nil {
		t.Fatal("corruption accepted")
	}
	if err := Fetch(dir, "fa.tzf"); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(path); err != nil {
		t.Fatal(err)
	}
	payload[10] ^= 1
	if err := os.WriteFile(path, []byte("previous"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := Fetch(dir, "fa.tzf"); err == nil {
		t.Fatal("wrong digest accepted")
	}
	if b, _ := os.ReadFile(path); string(b) != "previous" {
		t.Fatal("failed repair destroyed existing file")
	}
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 3 {
		t.Fatal(files, err)
	}
}
