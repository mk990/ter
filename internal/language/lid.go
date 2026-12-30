package language

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/mk990/ter/internal/tensor"
)

// TinyLID v1 uses row-major dense or group-quantized 4-bit matrices.
type Detector struct {
	tensor.Weights
	dim, heads, layers int
	en, fa             int
}

func Parse(b []byte) (m *Detector, err error) {
	defer func() {
		if v := recover(); v != nil {
			m = nil
			err = fmt.Errorf("invalid TinyLID file: %v", v)
		}
	}()
	take := func(n int) []byte { v := b[:n]; b = b[n:]; return v }
	u := func() int { return int(binary.LittleEndian.Uint32(take(4))) }
	if string(take(4)) != "TLID" || u() != 1 {
		return nil, fmt.Errorf("expected TinyLID v1")
	}
	bins, d, heads, layers, langs := tensor.Bounded(u(), 256), tensor.Bounded(u(), 1024), tensor.Bounded(u(), 64), tensor.Bounded(u(), 16), tensor.Bounded(u(), 4096)
	if d < 4 || d%heads != 0 || d%2 != 0 {
		panic("bad encoder dimensions")
	}
	w := tensor.Weights{}
	m = &Detector{w, d, heads, layers, -1, -1}
	ff := make([]int, layers)
	for i := range ff {
		ff[i] = tensor.Bounded(u(), 8192)
	}
	for i := 0; i < langs; i++ {
		name := string(take(int(take(1)[0])))
		code, _, _ := strings.Cut(name, "\x00")
		switch code {
		case "en":
			m.en = i
		case "fa":
			m.fa = i
		}
	}
	if m.en < 0 || m.fa < 0 {
		panic("missing English or Persian")
	}
	dense := func(n int) tensor.Vector {
		raw := take(n * 4)
		v := make(tensor.Vector, n)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return v
	}
	mat := func(r, c int) tensor.Vector {
		kind := take(1)[0]
		if u() != r || u() != c {
			panic("tensor shape mismatch")
		}
		n := r * c
		if kind == 0 {
			return dense(n)
		}
		group := u()
		if kind != 1 || group == 0 || n%group != 0 || n%2 != 0 {
			panic("bad quantization")
		}
		scales := take(2 * (n / group))
		data := take(n / 2)
		v := make(tensor.Vector, n)
		for i := range v {
			v[i] = (float32(data[i/2]>>(4*(i%2))&15) - 8) * tensor.Half(binary.LittleEndian.Uint16(scales[2*(i/group):]))
		}
		return v
	}
	linear := func(k string, r, c int) { w[k] = mat(r, c); w[k+"b"] = mat(r, 1) }
	ln := func(k string) { linear(k, d, 1) }
	w["mel"] = dense(bins * 201)
	linear("conv1", d, bins*3)
	linear("conv2", d, d*3)
	for i, f := range ff {
		k := fmt.Sprintf("%d.", i)
		ln(k + "n1")
		linear(k+"q", d, d)
		w[k+"k"] = mat(d, d)
		linear(k+"v", d, d)
		linear(k+"o", d, d)
		ln(k + "n2")
		linear(k+"up", f, d)
		linear(k+"down", d, f)
	}
	ln("out")
	linear("pool", 1, d)
	ln("norm")
	linear("head", langs, d)
	if len(b) != 0 {
		panic("unexpected trailing data")
	}
	return m, nil
}

func (m *Detector) linear(k string, x tensor.Vector) tensor.Vector {
	y := m.Mul(k, x)
	if b := m.Weights[k+"b"]; b != nil {
		tensor.Add(y, b, 1)
	}
	return y
}

func (m *Detector) norm(k string, x tensor.Vector) tensor.Vector {
	var mean, sq float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(len(x))
	for _, v := range x {
		a := float64(v) - mean
		sq += a * a
	}
	inv := 1 / math.Sqrt(sq/float64(len(x))+1e-5)
	y := make(tensor.Vector, len(x))
	for i, v := range x {
		y[i] = float32((float64(v)-mean)*inv)*m.Weights[k][i] + m.Weights[k+"b"][i]
	}
	return y
}

func gelu(x tensor.Vector) {
	for i, v := range x {
		x[i] = .5 * v * float32(1+math.Erf(float64(v)/math.Sqrt2))
	}
}

// Whisper-style 400-point periodic Hann spectrum with reflected boundaries.
// Use a precomputed Fourier basis to keep this independent of the ASR FFT.
func (m *Detector) mel(audio tensor.Vector) tensor.Frames {
	padded := make(tensor.Vector, (len(audio)+319)/320*320)
	copy(padded, audio)
	var re, im [201]tensor.Vector
	for k := range re {
		re[k] = make(tensor.Vector, 400)
		im[k] = make(tensor.Vector, 400)
		for i := range re[k] {
			a := 2 * math.Pi * float64(i) / 400
			w := .5 - .5*math.Cos(a)
			s, c := math.Sincos(a * float64(k))
			re[k][i] = float32(w * c)
			im[k][i] = float32(w * s)
		}
	}
	rows := make(tensor.Frames, len(padded)/160)
	tensor.ParallelRows(len(rows), func(t int) {
		frame := make(tensor.Vector, 400)
		for j := range frame {
			i := 160*t + j - 200
			if i < 0 {
				i = -i
			}
			if i >= len(padded) {
				i = 2*len(padded) - 2 - i
			}
			frame[j] = padded[i]
		}
		power := make(tensor.Vector, 201)
		for k := range power {
			a, b := tensor.Dot(frame, re[k]), tensor.Dot(frame, im[k])
			power[k] = a*a + b*b
		}
		rows[t] = m.Mul("mel", power)
	})
	peak := -10.
	for _, r := range rows {
		for i, v := range r {
			l := math.Log10(math.Max(1e-10, float64(v)))
			peak = math.Max(peak, l)
			r[i] = float32(l)
		}
	}
	for _, r := range rows {
		for i, v := range r {
			r[i] = float32((math.Max(peak-8, float64(v)) + 4) / 4)
		}
	}
	return rows
}

func (m *Detector) Detect(audio tensor.Vector) string {
	x := m.mel(audio)
	d := m.dim
	for step := 1; step <= 2; step++ {
		y := make(tensor.Frames, len(x)/step)
		key := fmt.Sprintf("conv%d", step)
		tensor.ParallelRows(len(y), func(t int) {
			patch := make(tensor.Vector, 3*len(x[0]))
			for j := 0; j < 3; j++ {
				i := step*t + j - 1
				if i >= 0 && i < len(x) {
					for c, v := range x[i] {
						patch[3*c+j] = v
					}
				}
			}
			y[t] = m.linear(key, patch)
			gelu(y[t])
		})
		x = y
	}
	for t, r := range x {
		for i := 0; i < d/2; i++ {
			s, c := math.Sincos(float64(t) * math.Pow(10000, -float64(i)/float64(d/2-1)))
			r[i] += float32(s)
			r[i+d/2] += float32(c)
		}
	}
	dh := d / m.heads
	for l := 0; l < m.layers; l++ {
		prefix := fmt.Sprintf("%d.", l)
		q, k, v := make(tensor.Frames, len(x)), make(tensor.Frames, len(x)), make(tensor.Frames, len(x))
		tensor.ParallelRows(len(x), func(i int) {
			z := m.norm(prefix+"n1", x[i])
			q[i] = m.linear(prefix+"q", z)
			k[i] = m.linear(prefix+"k", z)
			v[i] = m.linear(prefix+"v", z)
			tensor.Scale(q[i], 1/float32(math.Sqrt(float64(dh))))
		})
		tensor.ParallelRows(len(x), func(i int) {
			ctx := make(tensor.Vector, d)
			scores := make(tensor.Vector, len(x))
			for off := 0; off < d; off += dh {
				for j := range k {
					scores[j] = tensor.Dot(q[i][off:off+dh], k[j][off:])
				}
				tensor.Softmax(scores)
				for j, s := range scores {
					tensor.Add(ctx[off:off+dh], v[j][off:], s)
				}
			}
			tensor.Add(x[i], m.linear(prefix+"o", ctx), 1)
			z := m.linear(prefix+"up", m.norm(prefix+"n2", x[i]))
			gelu(z)
			tensor.Add(x[i], m.linear(prefix+"down", z), 1)
		})
	}
	valid := len(audio) / 320
	if valid < 1 {
		valid = 1
	}
	score := make(tensor.Vector, valid)
	for i := range score {
		x[i] = m.norm("out", x[i])
		score[i] = m.linear("pool", x[i])[0]
	}
	tensor.Softmax(score)
	pooled := make(tensor.Vector, d)
	for i, a := range score {
		tensor.Add(pooled, x[i], a)
	}
	logits := m.linear("head", m.norm("norm", pooled))
	if logits[m.fa] > logits[m.en] {
		return "fa"
	}
	return "en"
}
