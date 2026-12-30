package asr

import (
	"strings"

	"github.com/mk990/ter/internal/tensor"
)

// Update the optional recurrent predictor once per emitted token (including initial blank).
func (m *Recognizer) predict(ctx []int, h, c tensor.Vector) tensor.Vector {
	w := m.Weights
	const key = "decoder.embedding.weight"
	d := len(w[key]) / m.rows[key]
	emb := func(id int) tensor.Vector { return w[key][id*d : (id+1)*d] }
	k := m.cfg["dec_conv2_k"]
	if k < 2 {
		k = 1
	}
	width := tensor.Bounded(len(ctx)+1-k, len(ctx))
	var y tensor.Vector
	dw := append(tensor.Vector{}, w["decoder.conv2_dw.bias"]...)
	for t := 0; t < k; t++ {
		y = make(tensor.Vector, d)
		for j := range y {
			var v float32
			for q := 0; q < 4; q++ {
				for i := 0; i < width; i++ {
					v += w["decoder.conv.weight"][(4*j+q)*width+i] * emb(ctx[t+i])[j/4*4+q]
				}
			}
			if v > 0 {
				y[j] = v
			}
			if k > 1 {
				dw[j] += y[j] * w["decoder.conv2_dw.weight"][j*k+t]
			}
		}
	}
	if k > 1 {
		z := m.linear("decoder.conv2_in", dw)
		mid := z[:d/2]
		for j := range mid {
			g := z[d/2+j]
			mid[j] *= g * sigmoid(g)
		}
		tensor.Add(y, m.linear("decoder.conv2_out", mid), w["decoder.conv2_gate.g"][0])
	}
	if n := len(h); n > 0 {
		const p = "decoder.lstm."
		gates := w.Mul(p+"weight_ih_l0", emb(ctx[len(ctx)-1]))
		tensor.Add(gates, w.Mul(p+"weight_hh_l0", h), 1)
		tensor.Add(gates, w[p+"bias_ih_l0"], 1)
		tensor.Add(gates, w[p+"bias_hh_l0"], 1)
		for j := range h {
			c[j] = sigmoid(gates[n+j])*c[j] + sigmoid(gates[j])*tanh(gates[2*n+j])
			h[j] = sigmoid(gates[3*n+j]) * tanh(c[j])
		}
		tensor.Add(y, m.linear("decoder.lstm_proj", h), w["decoder.lstm_gate_m.g"][0])
	}
	if l := w["lang_dec.weight"]; l != nil {
		tensor.Add(y, l[m.lang*d:], 1)
	}
	return m.linear("joiner.decoder_proj", y)
}

func (m *Recognizer) decode(x tensor.Frames) string {
	ctx := make([]int, tensor.Bounded(m.cfg["context"], 16))
	n := len(m.Weights["decoder.lstm.bias_hh_l0"]) / 4
	h, c := make(tensor.Vector, n), make(tensor.Vector, n)
	pred := m.predict(ctx, h, c)
	shared, size := m.cfg["shared"], m.cfg["lang_size"]
	first := shared + size
	if v, ok := m.cfg["first_block_all"]; ok && v == 0 && m.lang != 0 {
		first = shared
	}
	lo := shared + m.lang*size
	duration := m.Weights["joiner.duration_linear.weight"] != nil
	var out strings.Builder
	run := 0
	for i := 0; i < len(x); {
		joint := m.linear("joiner.encoder_proj", x[i])
		for j := range joint {
			joint[j] = tanh(joint[j] + pred[j])
		}
		logits := m.linear("joiner.output_linear", joint)
		id := tensor.Argmax(logits[:first], 0)
		if m.lang > 0 && size > 0 {
			other := tensor.Argmax(logits[:lo+size], lo)
			if logits[other] > logits[id] {
				id = other
			}
		}
		step, limit := 0, 3
		if id == 0 {
			step = 1
		}
		if duration {
			step = tensor.Argmax(m.linear("joiner.duration_linear", joint), step)
			limit = 5
		}
		if id != 0 {
			if id != 12 {
				out.WriteString(m.pieces[id])
			}
			copy(ctx, ctx[1:])
			ctx[len(ctx)-1] = id
			pred = m.predict(ctx, h, c)
		}
		run++
		if step == 0 && run >= limit {
			step = 1
		}
		if step > 0 {
			run = 0
		}
		i += step
	}
	return strings.TrimSpace(strings.ReplaceAll(out.String(), "▁", " "))
}
