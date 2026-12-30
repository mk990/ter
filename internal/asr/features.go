package asr

import (
	"math"
	"math/cmplx"

	"github.com/mk990/ter/internal/tensor"
)

// 25 ms reflected frames, 10 ms hop, Povey window and 80 log-mel bins.
func features(x tensor.Vector) tensor.Frames {
	out := make(tensor.Frames, (len(x)+80)/160)
	var window [400]float64
	for i := range window {
		window[i] = math.Pow(.5-.5*math.Cos(2*math.Pi*float64(i)/399), .85)
	}
	mel := func(hz float64) float64 { return math.Log1p(hz / 700) }
	var bin [256]float64
	for i := range bin {
		bin[i] = 81 * (mel(float64(i)*16000/512) - mel(20)) / (mel(7600) - mel(20))
	}
	for i := range out {
		var a [512]complex128
		var mean float64
		for j := range window {
			k := 160*i - 120 + j
			if k < 0 {
				k = -k - 1
			}
			if k >= len(x) {
				k = 2*len(x) - k - 1
			}
			a[j] = complex(float64(x[k]), 0)
			mean += float64(x[k]) / 400
		}
		prev := real(a[0]) - mean
		for j, w := range window {
			v := real(a[j]) - mean
			a[j] = complex((v-.97*prev)*w, 0)
			prev = v
		}
		for j, k := 1, 0; j < 512; j++ {
			bit := 256
			for k&bit != 0 {
				k ^= bit
				bit >>= 1
			}
			k |= bit
			if j < k {
				a[j], a[k] = a[k], a[j]
			}
		}
		for step := 1; step < 512; step *= 2 {
			root := cmplx.Rect(1, -math.Pi/float64(step))
			for k := 0; k < 512; k += 2 * step {
				z := complex(1, 0)
				for j := k; j < k+step; j++ {
					v := z * a[j+step]
					a[j], a[j+step] = a[j]+v, a[j]-v
					z *= root
				}
			}
		}
		y := make(tensor.Vector, 80)
		for k, f := range bin {
			if f < 0 || f >= 81 {
				continue
			}
			j := int(f)
			v := cmplx.Abs(a[k])
			p := v * v
			frac := f - float64(j)
			if j > 0 {
				y[j-1] += float32(p * (1 - frac))
			}
			if j < 80 {
				y[j] += float32(p * frac)
			}
		}
		for j, v := range y {
			y[j] = float32(math.Log(math.Max(float64(v), 1.0/(1<<23))))
		}
		out[i] = y
	}
	return out
}
