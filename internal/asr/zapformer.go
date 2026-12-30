package asr

import (
	"math"
	"math/cmplx"
	"strconv"

	"github.com/mk990/ter/internal/tensor"
)

func swash(x tensor.Vector, _ bool) {
	for i, v := range x {
		x[i] = float32(.25*math.Log1p(math.Exp(4*float64(v)-1)) - .08*float64(v) - .07831542)
	}
}

func rms(w tensor.Weights, k string, x tensor.Vector) {
	e := w[k+".eps"][0]
	tensor.Scale(x, w[k+".scale"][0]/float32(math.Sqrt(float64(tensor.Dot(x, x))/float64(len(x))+math.Max(1e-12, float64(e*e)))))
}

// Project signed time offsets onto 64 logarithmically spaced frequency bands.
func angularBasis(t int) tensor.Frames {
	var freq [64]float64
	for j := range freq {
		freq[j] = math.Pi * .001 * (math.Pow(1001, float64(j)/63) - 1)
	}
	basis := make(tensor.Frames, 2*t-1)
	for i := range basis {
		basis[i] = make(tensor.Vector, 128)
	}
	for k, f := range freq {
		left, right := freq[1], freq[63]-freq[62]
		if k > 0 {
			left = f - freq[k-1]
		}
		if k < 63 {
			right = freq[k+1] - f
		}
		basis[t-1][k] = 1
		for j := 1; j < t; j++ {
			d := float64(j)
			center := cmplx.Rect(1, f*d)
			a := (center - cmplx.Rect(1, (f-right)*d)) / complex(right, 0)
			b := (center - cmplx.Rect(1, (f+left)*d)) / complex(left, 0)
			v := (a + b) / complex(.5*(left+right)*d*d, 0)
			pos, neg := basis[t-1+j], basis[t-1-j]
			pos[k], neg[k] = float32(real(v)), float32(real(v))
			pos[64+k], neg[64+k] = float32(imag(v)), -float32(imag(v))
		}
	}
	return basis
}

func (m *Recognizer) zapAttention(k string, x, orig, basis tensor.Frames, h, q, p int) {
	normed := make(tensor.Frames, len(x))
	for i, v := range orig {
		normed[i] = append(tensor.Vector{}, v...)
		rms(m.Weights, k+".in_norm", normed[i])
	}
	z := m.projectRows(k+".qkp_in_proj", normed)
	pos := m.projectRows(k+".rel_pos", basis)
	vg := m.projectRows(k+".vg_in_proj", x)
	d := len(vg[0]) / 3
	for _, v := range vg {
		for j := 0; j < d; j++ {
			v[j] *= sigmoid(v[d+j])
		}
	}
	mean := m.Weights[k+".weighted_mean.weights"]
	sum := make(tensor.Vector, d)
	scores := make(tensor.Vector, len(x))
	scale := float32(1 / math.Sqrt(float64(q)))
	for i, r := range z {
		y := make(tensor.Vector, d)
		for a := 0; a < h; a++ {
			query := r[a*q : (a+1)*q]
			part := r[2*h*q+a*p : 2*h*q+(a+1)*p]
			for j, u := range z {
				scores[j] = scale*tensor.Dot(query, u[(h+a)*q:]) + tensor.Dot(part, pos[len(x)-1+j-i][a*p:])
			}
			tensor.Softmax(scores)
			off := a * (d / h)
			for j, v := range scores {
				tensor.Add(y[off:off+d/h], vg[j][off:], v)
			}
		}
		for j := range y {
			sum[j] += vg[i][j]
			y[j] = (y[j] + sum[j]*mean[j]/float32(i+1)) * sigmoid(vg[i][2*d+j])
		}
		tensor.Add(x[i], m.linear(k+".out_proj", y), 1)
	}
}

func (m *Recognizer) zapConv(k string, x tensor.Frames) {
	d := len(x[0])
	z := make(tensor.Frames, len(x))
	tensor.ParallelRows(len(x), func(i int) {
		v := x[i]
		u := append(tensor.Vector{}, v...)
		tensor.Scale(u, 3)
		z[i] = m.linear(k+".in_proj", u)
	})
	w, mean := m.Weights[k+".depthwise_conv.weight"], m.Weights[k+".weighted_mean.weights"]
	width := len(w) / d
	sum := make(tensor.Vector, d)
	for i, r := range z {
		y := make(tensor.Vector, d)
		for j := range y {
			sum[j] += r[j]
			v := sum[j] * mean[j] / float32(i+1)
			for l := 0; l < width && l <= i; l++ {
				v += w[(j+1)*width-1-l] * z[i-l][j]
			}
			y[j] = v * sigmoid(r[d+j])
		}
		tensor.SiLU(y)
		tensor.Add(x[i], m.linear(k+".out_proj", y), 1)
	}
}

func (m *Recognizer) zapLayer(k string, x, basis tensor.Frames, h, q, p int) {
	orig := make(tensor.Frames, len(x))
	for i, r := range x {
		orig[i] = append(tensor.Vector{}, r...)
	}
	ff := func(key string) {
		tensor.ParallelRows(len(x), func(i int) {
			r := x[i]
			v := m.linear(key+".in_proj", r)
			tensor.SiLU(v)
			tensor.Add(r, m.linear(key+".out_proj", v), 1)
		})
	}
	ff(k + ".feed_forward1")
	m.zapAttention(k+".self_attn", x, orig, basis, h, q, p)
	if m.Weights[k+".conv_module.in_proj.weight"] != nil {
		m.zapConv(k+".conv_module", x)
		ff(k + ".feed_forward2")
	}
	param := func(name string) float64 { return float64(m.Weights[k+".norm."+name][0]) }
	count := 100 * math.Abs(param("ballast_frames"))
	sum := count * math.Pow(param("ballast_rms"), 2)
	for i, r := range x {
		for j, v := range orig[i] {
			r[j] = v + .25*(r[j]-v)
		}
		count++
		sum += float64(tensor.Dot(r, r)) / float64(len(r))
		factor := param("scale")*math.Sqrt(count/math.Max(sum, 1e-12)) + param("offset")
		for j, v := range r {
			r[j] = float32(math.Max(-5, math.Min(5, float64(v)*factor)))
		}
	}
}

// Each stack packs adjacent frames, processes them at a reduced rate and
// maps its residual back through the transpose of the input projection.
func (m *Recognizer) zapEncoder(x tensor.Frames) tensor.Frames {
	ns := tensor.Bounded(m.cfg["n_stacks"], 16)
	multiple := 1
	for i := 0; i < ns; i++ {
		if d := tensor.Bounded(m.cfg["downsampling_factor."+strconv.Itoa(i)], 64); d > multiple {
			multiple = d
		}
	}
	width := len(x[0])
	buf := make(tensor.Vector, 0, ((len(x)+multiple-1)/multiple)*multiple*width)
	for _, r := range x {
		buf = append(buf, r...)
	}
	for len(buf) < cap(buf) {
		buf = append(buf, x[len(x)-1]...)
	}
	for i := 0; i < ns; i++ {
		suffix := "." + strconv.Itoa(i)
		k := "encoder.encoders" + suffix
		cfg := func(key string) int { return tensor.Bounded(m.cfg[key+suffix], 1024) }
		stride := width * cfg("downsampling_factor")
		a := make(tensor.Frames, len(buf)/stride)
		res := make(tensor.Frames, len(a))
		scales := m.Weights[k+".residual_scales"]
		tensor.ParallelRows(len(a), func(j int) {
			a[j] = m.linear(k+".proj", buf[j*stride:(j+1)*stride])
			res[j] = append(tensor.Vector{}, a[j]...)
			tensor.Scale(res[j], scales[0])
			tensor.Scale(a[j], m.Weights[k+".input_scale"][0])
		})
		basis := angularBasis(len(a))
		for l := 0; l < cfg("num_encoder_layers"); l++ {
			m.zapLayer(k+".layers."+strconv.Itoa(l), a, basis, cfg("num_heads"), cfg("query_head_dim"), cfg("pos_head_dim"))
			for j, r := range a {
				tensor.Add(res[j], r, scales[l+1])
			}
		}
		w := m.Weights[k+".proj.weight"]
		tensor.ParallelRows(len(res), func(j int) {
			r := res[j]
			for c, v := range r {
				tensor.Add(buf[j*stride:(j+1)*stride], w[c*stride:], v)
			}
		})
	}
	ds := m.cfg["output_downsampling_factor"]
	if ds == 0 {
		ds = 2
	}
	y := make(tensor.Frames, (len(x)+ds-1)/ds)
	for i := range y {
		y[i] = buf[i*width*ds : (i+1)*width*ds]
		rms(m.Weights, "encoder.out_norm", y[i])
	}
	return y
}
