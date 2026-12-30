package language

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/mk990/ter/internal/tensor"
)

func TestLanguageFallback(t *testing.T) {
	if Script("سلام، امروز چطوری؟") != "fa" || Script("How are you?") != "en" {
		t.Fatal("wrong language")
	}
}

// Tiny fixture exercises the complete TLID input, attention and output paths.
func TestLID(t *testing.T) {
	var b bytes.Buffer
	u := func(v int) { binary.Write(&b, binary.LittleEndian, uint32(v)) }
	b.WriteString("TLID")
	for _, v := range []int{1, 2, 4, 1, 1, 2, 4} {
		u(v)
	}
	b.WriteString("\x02en\x02fa")
	b.Write(make([]byte, 2*201*4))
	mat := func(r, c int) { b.WriteByte(0); u(r); u(c); b.Write(make([]byte, 4*r*c)) }
	linear := func(r, c int) { mat(r, c); mat(r, 1) }
	linear(4, 6)
	linear(4, 12)
	linear(4, 1)
	linear(4, 4)
	mat(4, 4)
	linear(4, 4)
	linear(4, 4)
	linear(4, 1)
	linear(4, 4)
	linear(4, 4)
	linear(4, 1)
	linear(1, 4)
	linear(4, 1)
	linear(2, 4)
	data := b.Bytes()
	data[len(data)-1] = 0x40
	m, err := Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	if m.Detect(make(tensor.Vector, 4800)) != "fa" {
		t.Fatal("expected Persian")
	}
	if _, err := Parse(data[:len(data)-1]); err == nil {
		t.Fatal("truncated TLID accepted")
	}
}
