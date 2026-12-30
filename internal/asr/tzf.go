package asr

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/mk990/ter/internal/tensor"
)

type Recognizer struct {
	tensor.Weights
	cfg    map[string]int
	rows   map[string]int
	pieces []string
	lang   int
}

// TinyASR TZF stores row-padded integer tensors with one scale per group.
func Parse(b []byte, lang string) (m *Recognizer, err error) {
	defer func() {
		if x := recover(); x != nil {
			m = nil
			err = fmt.Errorf("invalid TinyASR model: %v", x)
		}
	}()
	if len(b) < 4 || string(b[:3]) != "TZF" || b[3] < '2' || b[3] > '7' {
		return nil, fmt.Errorf("expected TZF2–7 model")
	}
	b = b[:len(b):len(b)]
	p := 4
	take := func(n int) []byte { v := b[p : p+n]; p += n; return v }
	u := func() int { return int(binary.LittleEndian.Uint32(take(4))) }
	str := func() string { return string(take(int(binary.LittleEndian.Uint16(take(2))))) }
	align := func() { p = (p + 3) &^ 3 }
	m = &Recognizer{Weights: tensor.Weights{}, cfg: map[string]int{}, rows: map[string]int{}, lang: -1}
	for i := u(); i > 0; i-- {
		k := str()
		m.cfg[k] = int(int32(u()))
	}
	meta := map[string]string{}
	if b[3] >= '3' {
		for i := u(); i > 0; i-- {
			k := str()
			meta[k] = str()
		}
	}
	if meta["arch"] == "zapformer" || m.cfg["arch"] == 1 {
		m.cfg["arch"] = 1
	}
	for i := 0; i < tensor.Bounded(m.cfg["n_langs"], 256); i++ {
		k := "lang." + strconv.Itoa(i)
		code := meta[k]
		if code == "" {
			if id, ok := m.cfg[k]; ok && id == 7 {
				code = "fa"
			} else if i == 0 && m.cfg[k] == 0 {
				code = "en"
			}
		}
		if code == lang {
			m.lang = i
		}
	}
	if m.lang < 0 {
		return nil, fmt.Errorf("language %s absent from model", lang)
	}
	total := 0
	for i := u(); i > 0; i-- {
		k := str()
		integer := take(1)[0] == 1
		nd := int(take(1)[0])
		n, r := 1, 1
		for j := 0; j < nd; j++ {
			d := tensor.Bounded(u(), 1<<26)
			if j == 0 {
				r = d
			}
			n *= tensor.Bounded(d, (1<<26)/n)
		}
		total += n
		if total > 150000000 {
			panic("model too large")
		}
		m.rows[k] = r
		var v tensor.Vector
		if !integer {
			align()
			raw := take(n * 4)
			v = make(tensor.Vector, n)
			for j := range v {
				v[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:]))
			}
		} else {
			bits := take(1)[0]
			g := tensor.Bounded(u(), 1<<20)
			st := take(1)[0]
			width := n / r
			stride := (width + g - 1) / g * g
			if bits != 4 && bits != 8 || stride > 300000000/r {
				panic("unsupported tensor")
			}
			align()
			raw := take((stride*r*int(bits/4) + 1) / 2)
			align()
			scales := make(tensor.Vector, stride*r/g)
			for j := range scales {
				if st == 1 {
					scales[j] = tensor.Half(binary.LittleEndian.Uint16(take(2)))
				} else {
					scales[j] = math.Float32frombits(uint32(u()))
				}
			}
			v = make(tensor.Vector, n)
			for j := range v {
				q := j/width*stride + j%width
				var code int8
				if bits == 4 {
					code = int8(raw[q/2]>>(4*(q%2))&15) - 8
				} else {
					code = int8(raw[q])
				}
				v[j] = float32(code) * scales[q/g]
			}
		}
		m.Weights[k] = v
	}
	for i := u(); i > 0; i-- {
		m.pieces = append(m.pieces, str())
	}
	return m, nil
}

func (m *Recognizer) linear(k string, x tensor.Vector) tensor.Vector {
	y := m.Mul(k+".weight", x)
	if b := m.Weights[k+".bias"]; b != nil {
		tensor.Add(y, b, 1)
	}
	return y
}

func (m *Recognizer) projectRows(k string, x tensor.Frames) tensor.Frames {
	y := make(tensor.Frames, len(x))
	tensor.ParallelRows(len(x), func(i int) { y[i] = m.linear(k, x[i]) })
	return y
}

func (m *Recognizer) biasNorm(k string, x tensor.Vector) {
	bias := m.Weights[k+".bias"]
	var sq float64
	for i, v := range x {
		d := float64(v - bias[i])
		sq += d * d
	}
	s := float32(math.Exp(float64(m.Weights[k+".log_scale"][0])) / math.Sqrt(sq/float64(len(x))))
	for i := range x {
		x[i] *= s
	}
}

func recognize(path, lang string, x tensor.Vector) (out string, err error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return "", fmt.Errorf("%w (run ter -setup-asr)", e)
	}
	m, e := Parse(b, lang)
	if e != nil {
		return "", e
	}
	return m.Transcribe(x)
}

func (m *Recognizer) Transcribe(x tensor.Vector) (out string, err error) {
	defer func() {
		if v := recover(); v != nil {
			err = fmt.Errorf("incompatible TinyASR weights: %v", v)
		}
	}()
	return m.decode(m.encoder(m.frontend(features(x)))), nil
}
