package tensor

import (
	"math"
)

type Vector = []float32
type Frames = []Vector
type Weights map[string]Vector

func Dot(a, b Vector) float32 {
	// Independent accumulators avoid a dependency chain on long rows.
	var u, v, w, z float32
	b = b[:len(a)]
	for len(a) >= 4 && len(b) >= 4 {
		u += a[0] * b[0]
		v += a[1] * b[1]
		w += a[2] * b[2]
		z += a[3] * b[3]
		a = a[4:]
		b = b[4:]
	}
	for i, x := range a {
		u += x * b[i]
	}
	return (u + v) + (w + z)
}

func (w Weights) Mul(k string, x Vector) Vector {
	a := w[k]
	if len(a) == 0 {
		panic(k)
	}
	y := make(Vector, len(a)/len(x))
	if len(a) >= 5000000 {
		ParallelRows(len(y), func(i int) { y[i] = Dot(x, a[i*len(x):]) })
	} else {
		for i := range y {
			y[i] = Dot(x, a[i*len(x):])
		}
	}
	return y
}

func Add(x, y Vector, c float32) {
	for i := range x {
		x[i] += c * y[i]
	}
}

func Softmax(x Vector) {
	mx := x[0]
	for _, v := range x {
		if v > mx {
			mx = v
		}
	}
	var s float32
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - mx)))
		s += x[i]
	}
	for i := range x {
		x[i] /= s
	}
}

func SiLU(x Vector) {
	for i, v := range x {
		x[i] = v / float32(1+math.Exp(-float64(v)))
	}
}

func Half(h uint16) float32 {
	s := float32(1)
	if h&32768 != 0 {
		s = -1
	}
	e := h >> 10 & 31
	f := h & 1023
	if e == 0 {
		return s * float32(f) / 16777216
	}
	return s * math.Float32frombits(uint32(e+112)<<23|uint32(f)<<13)
}

func Argmax(x Vector, start int) int {
	best := start
	for i := start + 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	return best
}

func Scale(x Vector, s float32) {
	for i := range x {
		x[i] *= s
	}
}

func Bounded(n, limit int) int {
	if n < 1 || n > limit {
		panic("invalid tensor dimension")
	}
	return n
}
