package asr

import (
	"math"
	"strconv"

	"github.com/mk990/ter/internal/tensor"
)

func swoosh(x tensor.Vector, left bool) {
	shift, c := 1., .3132617
	if left {
		shift, c = 4, .035
	}
	for i, v := range x {
		x[i] = float32(math.Log1p(math.Exp(float64(v)-shift)) - .08*float64(v) - c)
	}
}

func sigmoid(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }

func tanh(v float32) float32 { return float32(math.Tanh(float64(v))) }

// Rows are time steps. Within a row each channel holds contiguous frequency bins.
func (m *Recognizer) frontend(x tensor.Frames) tensor.Frames {
	const p = "encoder_embed."
	zap := m.cfg["arch"] == 1
	activate := swoosh
	if zap {
		activate = swash
	}
	freq := 80
	for _, spec := range []struct {
		name        string
		st, sf, pad int
	}{{"0", 1, 1, 1}, {"4", 2, 2, 0}, {"7", 1, 2, 0}} {
		if zap {
			switch spec.name {
			case "4":
				spec.name = "3"
			case "7":
				spec.name = "5"
			}
		}
		k := p + "conv." + spec.name
		cin, cout := len(x[0])/freq, m.rows[k+".weight"]
		nf := (freq+2*spec.pad-3)/spec.sf + 1

		y := make(tensor.Frames, (len(x)-3)/spec.st+1)
		tensor.ParallelRows(len(y), func(i int) {
			patch := make(tensor.Vector, 9*cin)
			y[i] = make(tensor.Vector, cout*nf)
			for f := 0; f < nf; f++ {
				for c := 0; c < cin; c++ {
					for q := 0; q < 9; q++ {
						b := f*spec.sf + q%3 - spec.pad
						var v float32
						if b >= 0 && b < freq {
							v = x[i*spec.st+q/3][c*freq+b]
						}
						patch[c*9+q] = v
					}
				}
				z := m.linear(k, patch)
				activate(z, false)
				for c, v := range z {
					y[i][c*nf+f] = v
				}
			}
		})
		x, freq = y, nf
	}
	const cn = p + "convnext."
	w := m.Weights[cn+"depthwise_conv.weight"]
	y := make(tensor.Frames, len(x))
	tensor.ParallelRows(len(x), func(i int) {
		row := x[i]
		h := append(tensor.Vector{}, row...)
		for f := 0; f < freq; f++ {
			a := append(tensor.Vector{}, m.Weights[cn+"depthwise_conv.bias"]...)
			for q := 0; q < 49; q++ {
				t, b := i+q/7-3, f+q%7-3
				if t < 0 || t >= len(x) || b < 0 || b >= freq {
					continue
				}
				for c := range a {
					a[c] += x[t][c*freq+b] * w[c*49+q]
				}
			}
			z := m.linear(cn+"pointwise_conv1", a)
			activate(z, true)
			for c, v := range m.linear(cn+"pointwise_conv2", z) {
				h[c*freq+f] += v
			}
		}
		y[i] = m.linear(p+"out", h)
		if zap {
			tensor.Scale(y[i], .15)
		} else {
			m.biasNorm(p+"out_norm", y[i])
		}
		tensor.Add(y[i], m.Weights["lang_embed.weight"][m.lang*len(y[i]):], 1)
	})
	return y
}

func downsample(x tensor.Frames, bias tensor.Vector) tensor.Frames {
	b := append(tensor.Vector{}, bias...)
	tensor.Softmax(b)
	n := len(b)
	y := make(tensor.Frames, (len(x)+n-1)/n)
	for i := range y {
		y[i] = make(tensor.Vector, len(x[0]))
		for j, v := range b {
			t := i*n + j
			if t >= len(x) {
				t = len(x) - 1
			}
			tensor.Add(y[i], x[t], v)
		}
	}
	return y
}

func blend(x, orig, scale tensor.Vector) {
	for i, v := range x {
		x[i] = orig[i] + scale[i]*(v-orig[i])
	}
}

func relativePositions(n, d int) tensor.Frames {
	y := make(tensor.Frames, 2*n-1)
	s := math.Sqrt(float64(d))
	for i := range y {
		v := float64(i - n + 1)
		a := math.Atan(math.Copysign(s*math.Log1p(math.Abs(v)/s), v) * 2 * math.Pi / float64(d))
		y[i] = make(tensor.Vector, d)
		for j := 0; j < d/2; j++ {
			sn, cs := math.Sincos(a * float64(j+1))
			y[i][2*j], y[i][2*j+1] = float32(cs), float32(sn)
		}
		y[i][d-1] = 1
	}
	return y
}

// Each layer reuses its attention probabilities for three different value projections.
func (m *Recognizer) attention(k string, x, pe tensor.Frames, heads, qd, pd int) []tensor.Frames {
	z := m.projectRows(k+".in_proj", x)
	pos := m.projectRows(k+".linear_pos", pe)
	a := make([]tensor.Frames, heads)
	for h := range a {
		a[h] = make(tensor.Frames, len(x))
		for i, v := range z {
			q := v[h*qd : (h+1)*qd]
			p := v[2*heads*qd+h*pd : 2*heads*qd+(h+1)*pd]
			row := make(tensor.Vector, len(x))
			for j, u := range z {
				row[j] = tensor.Dot(q, u[(heads+h)*qd:]) + tensor.Dot(p, pos[len(x)-1+j-i][h*pd:])
			}
			tensor.Softmax(row)
			a[h][i] = row
		}
	}
	return a
}

func (m *Recognizer) attend(k string, x tensor.Frames, a []tensor.Frames, nonlinear bool) {
	z := m.projectRows(k+".in_proj", x)
	values := make(tensor.Frames, len(x))
	if nonlinear {
		a = a[:1]
		for i, r := range z {
			d := len(r) / 3
			values[i] = r[d : 2*d]
			for j := range values[i] {
				values[i][j] *= tanh(r[j])
			}
		}
	} else {
		values = z
	}
	d := len(values[0]) / len(a)
	tensor.ParallelRows(len(x), func(i int) {
		r := x[i]
		y := make(tensor.Vector, len(values[0]))
		for h, head := range a {
			for t, v := range head[i] {
				tensor.Add(y[h*d:(h+1)*d], values[t][h*d:], v)
			}
		}
		if nonlinear {
			for j := range y {
				y[j] *= z[i][2*d+j]
			}
		}
		tensor.Add(r, m.linear(k+".out_proj", y), 1)
	})
}

func (m *Recognizer) conv(k string, x tensor.Frames) {
	z := m.projectRows(k+".in_proj", x)
	d := len(x[0])
	for _, r := range z {
		for j := 0; j < d; j++ {
			r[j] *= sigmoid(r[d+j])
		}
	}
	p := k + ".depthwise_conv."
	w := m.Weights
	cw, bw := w[p+"causal_conv.weight"], w[p+"chunkwise_conv.weight"]
	scale := w[p+"chunkwise_conv_scale"]
	width := len(bw) / d
	half := width/2 + 1
	tensor.ParallelRows(len(x), func(i int) {
		row := x[i]
		y := make(tensor.Vector, d)
		for j := range y {
			c, b := w[p+"causal_conv.bias"][j], w[p+"chunkwise_conv.bias"][j]
			for q := 0; q < width; q++ {
				t := i + q - width/2
				if t < 0 || t >= len(x) {
					continue
				}
				v := z[t][j]
				if q < half {
					c += v * cw[j*half+q]
				}
				b += v * bw[j*width+q]
			}
			s := float32(1)
			if i < width {
				s += scale[j*width+i]
			}
			if r := i + width - len(x); r >= 0 {
				s += scale[(j+d)*width+r]
			}
			y[j] = c + s*b
		}
		swoosh(y, false)
		tensor.Add(row, m.linear(k+".out_proj", y), 1)
	})
}

func (m *Recognizer) zipLayer(k string, x, pe tensor.Frames, h, q, p int) {
	orig := make(tensor.Frames, len(x))
	for i, r := range x {
		orig[i] = append(tensor.Vector{}, r...)
	}
	a := m.attention(k+".self_attn_weights", x, pe, h, q, p)
	ff := func(num string) {
		prefix := k + ".feed_forward" + num
		tensor.ParallelRows(len(x), func(i int) {
			r := x[i]
			v := m.linear(prefix+".in_proj", r)
			swoosh(v, true)
			tensor.Add(r, m.linear(prefix+".out_proj", v), 1)
		})
	}
	ff("1")
	m.attend(k+".nonlin_attention", x, a, true)
	m.attend(k+".self_attn1", x, a, false)
	m.conv(k+".conv_module1", x)
	ff("2")
	for i, r := range x {
		blend(r, orig[i], m.Weights[k+".bypass_mid.bypass_scale"])
	}
	m.attend(k+".self_attn2", x, a, false)
	m.conv(k+".conv_module2", x)
	ff("3")
	for i, r := range x {
		m.biasNorm(k+".norm", r)
		blend(r, orig[i], m.Weights[k+".bypass.bypass_scale"])
	}
}

func (m *Recognizer) encoder(x tensor.Frames) tensor.Frames {
	// Retain the latest output for every channel, even when later stacks narrow.
	if m.cfg["arch"] == 1 {
		return m.zapEncoder(x)
	}
	full := make(tensor.Frames, len(x))
	for s := 0; s < tensor.Bounded(m.cfg["n_stacks"], 16); s++ {
		suffix := "." + strconv.Itoa(s)
		k := "encoder.encoders" + suffix
		cfg := func(name string) int { return tensor.Bounded(m.cfg[name+suffix], 4096) }
		d, ds := cfg("encoder_dim"), cfg("downsampling_factor")
		for i, r := range x {
			x[i] = make(tensor.Vector, d)
			copy(x[i], r)
		}
		y := x
		base := k
		if ds > 1 {
			y = downsample(x, m.Weights[k+".downsample.bias"])
			base += ".encoder"
		}
		pe := relativePositions(len(y), tensor.Bounded(m.cfg["pos_dim"], 1024))
		for l := 0; l < cfg("num_encoder_layers"); l++ {
			m.zipLayer(base+".layers."+strconv.Itoa(l), y, pe, cfg("num_heads"), cfg("query_head_dim"), cfg("pos_head_dim"))
		}
		for i, r := range x {
			if ds > 1 {
				z := append(tensor.Vector{}, y[i/ds]...)
				blend(z, r, m.Weights[k+".out_combiner.bypass_scale"])
				x[i] = z
			}
			if len(full[i]) < d {
				full[i] = make(tensor.Vector, d)
			}
			copy(full[i], x[i])
		}
	}
	return downsample(full, m.Weights["encoder.downsample_output.bias"])
}
