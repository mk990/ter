package translate

import (
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"

	"github.com/mk990/ter/internal/tensor"
)

type model struct {
	w        weights
	src, dst vocabulary
}

func openModel(dir, src, dst string) (*model, error) {
	return loadDirection(dir, src, dst, nil, nil)
}

func loadDirection(dir, src, dst string, shared weights, reverse *model) (*model, error) {
	m := &model{w: weights{}}
	for k, v := range shared {
		m.w[k] = v
	}
	for _, name := range []string{"core", src + "_in", dst + "_out", src, dst} {
		if name == "core" && shared != nil {
			continue
		}
		prefix := ""
		if name == src {
			prefix = "in."
		} else if name == dst {
			prefix = "out."
		}
		// Language packs are identical in either direction. Reuse their
		// embeddings, projections and tokenizer tables when switching languages.
		if reverse != nil && prefix != "" {
			old := "out."
			if name == src {
				m.src = reverse.dst
			} else {
				m.dst = reverse.src
				old = "in."
			}
			for key, data := range reverse.w {
				if strings.HasPrefix(key, old) {
					m.w[prefix+strings.TrimPrefix(key, old)] = data
				}
			}
			continue
		}
		v, e := m.w.load(filepath.Join(dir, name+".ttpack"), prefix)
		if e != nil {
			return nil, e
		}
		if name == src {
			m.src = v
		} else if name == dst {
			m.dst = v
		}
	}
	return m, nil
}

func norm(x, w tensor.Vector) tensor.Vector {
	y := make(tensor.Vector, len(x))
	s := float32(1 / math.Sqrt(float64(tensor.Dot(x, x))/float64(len(x))+1e-6))
	for i := range x {
		y[i] = x[i] * s * w[i]
	}
	return y
}

func (w weights) embed(p string, id int) tensor.Vector {
	x := w.mul(p+"emb_in_proj", w[p+"token_emb"][256*id:256*(id+1)])
	for i := range x {
		x[i] *= float32(math.Sqrt(640))
	}
	return x
}

// Every head and layer uses the same positional rotations.
var rotations = func() [512][32][2]float32 {
	var table [512][32][2]float32
	for i := 0; i < 32; i++ {
		freq := math.Pow(10000, -float64(i)/32)
		for pos := range table {
			s, c := math.Sincos(float64(pos) * freq)
			table[pos][i] = [2]float32{float32(s), float32(c)}
		}
	}
	return table
}()

func (w weights) project(p string, x tensor.Vector, pos int) tensor.Vector {
	y := w.mul(p+"_proj", x)
	gain := w[p+"_norm"]
	for k := 0; k < len(y); k += 64 {
		h := y[k : k+64]
		scale := float32(1 / math.Sqrt(float64(tensor.Dot(h, h))/64+1e-6))
		for i := range h {
			h[i] *= scale
			h[i] *= gain[i]
		}
		if pos > 0 {
			for i := 0; i < 32; i++ {
				s, c := rotations[pos][i][0], rotations[pos][i][1]
				// TinyTranslate stores the two RoPE components in separate halves of each head.
				a, b := i, i+32
				h[a], h[b] = h[a]*float32(c)-h[b]*float32(s), h[a]*float32(s)+h[b]*float32(c)
			}
		}
	}
	return y
}

type cache struct{ k, v []tensor.Vector }

func (c *cache) push(w weights, p string, x tensor.Vector, pos int) {
	c.k = append(c.k, w.project(p+"k", x, pos))
	c.v = append(c.v, w.mul(p+"v_proj", x))
}

func (c cache) attend(w weights, p string, x tensor.Vector, pos int) tensor.Vector {
	q := w.project(p+"q", x, pos)
	y := make(tensor.Vector, 640)
	scores := make(tensor.Vector, len(c.k))
	for h := 0; h < 10; h++ {
		off := h / (640 / len(c.k[0])) * 64
		for i, k := range c.k {
			scores[i] = tensor.Dot(q[h*64:h*64+64], k[off:]) / 8
		}
		tensor.Softmax(scores)
		for i, s := range scores {
			tensor.Add(y[h*64:h*64+64], c.v[i][off:], s)
		}
	}
	return w.mul(p+"o_proj", y)
}

type layer struct {
	weights
	p, l string
	n    [3]tensor.Vector
}

func (w weights) layer(side string, i, shared int) layer {
	a := layer{weights: w, p: fmt.Sprintf("%s_layers.%d.", side, i)}
	for j := range a.n {
		k := fmt.Sprintf("%snorm%d", a.p, j+1)
		if shared >= 0 {
			k = fmt.Sprintf("%s_lang_norms.%d.%d", side, shared, j)
			a.l = fmt.Sprintf("%s_lang_loras.%d.", side, shared)
		}
		a.n[j] = w[k]
	}
	return a
}

func (a layer) ff(x tensor.Vector, j int) {
	h := norm(x, a.n[j])
	p := a.p + "ffn."
	g := a.mul(p+"w_gate", h)
	tensor.SiLU(g)
	up := a.mul(p+"w_up", h)
	for i := range g {
		g[i] *= up[i]
	}
	tensor.Add(x, a.mul(p+"w_down", g), 1)
	if a.l != "" {
		r := a.mul(a.l+"down", norm(x, a.weights[a.l+"norm"]))
		tensor.SiLU(r)
		tensor.Add(x, a.mul(a.l+"up", r), 1)
	}
}

// Keep five normalized encoder depths for the decoder to mix independently.
func (w weights) encode(ids []int) [][]tensor.Vector {
	x := make([]tensor.Vector, len(ids))
	for i, id := range ids {
		x[i] = w.embed("in.", id)
	}
	var taps [][]tensor.Vector
	for i := 0; i < 14; i++ {
		a := w.layer("enc", i, i-4)
		p := a.p + "self_attn."
		var c cache
		normalized := make(tensor.Frames, len(x))
		for j, v := range x {
			normalized[j] = norm(v, a.n[0])
			c.push(w, p, normalized[j], j)
		}
		for j, v := range x {
			tensor.Add(v, c.attend(w, p, normalized[j], j), 1)
			a.ff(v, 1)
		}
		switch i + 1 {
		case 2, 5, 8, 11, 14:
			t := make([]tensor.Vector, len(x))
			for j, v := range x {
				t[j] = norm(v, w["enc_final_norm"])
			}
			taps = append(taps, t)
		}
	}
	return taps
}

func (m *model) translate(s string) (string, error) { return m.search(s, 3) }

func (m *model) search(s string, width int) (out string, err error) {
	defer func() {
		if e := recover(); e != nil {
			err = fmt.Errorf("invalid model: %v", e)
		}
	}()
	ids := m.src.encode(s)
	if len(ids) > 512 {
		return "", fmt.Errorf("input exceeds 512 tokens")
	}
	w := m.w
	taps := w.encode(ids)
	// Cross-attention keys and values are fixed. Self-attention grows one token at a time.
	var cross [8]cache
	var layers [8]layer
	for i := range layers {
		j := i
		if i >= 5 {
			j = -1
		}
		a := w.layer("dec", i, j)
		layers[i] = a
		mix := append(tensor.Vector{}, w["depth_logits"][i*5:i*5+5]...)
		tensor.Softmax(mix)
		for t := range ids {
			v := make(tensor.Vector, 640)
			for k, s := range mix {
				tensor.Add(v, taps[k][t], s)
			}
			cross[i].push(w, a.p+"cross_attn.", v, -1)
		}
	}
	type path struct {
		history [8]cache
		ids     []int
		score   float64
	}
	active := []path{{ids: []int{1}}}
	var best []int
	bestScore := math.Inf(-1)
	limit := 2*len(ids) + 16
	if limit > 512 {
		limit = 512
	}
	for pos := 0; pos < limit && len(active) > 0; pos++ {
		var candidates []path
		for _, b := range active {
			x := w.embed("out.", b.ids[pos])
			for i, a := range layers {
				p := a.p + "self_attn."
				h := norm(x, a.n[0])
				b.history[i].push(w, p, h, pos)
				tensor.Add(x, b.history[i].attend(w, p, h, pos), 1)
				tensor.Add(x, cross[i].attend(w, a.p+"cross_attn.", norm(x, a.n[1]), -1), 1)
				a.ff(x, 2)
			}
			logits := w.mul("out.token_emb", w.mul("emb_out_proj", norm(x, w["dec_final_norm"])))
			maskInvalidBytes(logits, b.ids)
			tensor.Softmax(logits)
			// Siblings share immutable prefix vectors but append to separate slice storage.
			for i, c := range b.history {
				b.history[i] = cache{c.k[:len(c.k):len(c.k)], c.v[:len(c.v):len(c.v)]}
			}
			for j := 0; j < width; j++ {
				id := tensor.Argmax(logits, 2)
				prob := logits[id]
				logits[id] = 0
				if prob == 0 {
					break
				}
				if width > 1 && repeatsPhrase(b.ids, id) {
					continue
				}
				next := append(b.ids[:len(b.ids):len(b.ids)], id)
				candidates = append(candidates, path{b.history, next, b.score + math.Log(float64(prob))})
			}
		}
		sort.SliceStable(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })
		active = nil
		for rank, b := range candidates {
			if rank >= width {
				break
			}
			if b.ids[pos+1] == 2 {
				score := b.score / math.Pow(float64(pos+6)/6, .65)
				if score > bestScore {
					bestScore = score
					best = b.ids
				}
			} else {
				active = append(active, b)
			}
		}
		if best != nil && (len(active) == 0 || active[0].score/math.Pow(float64(limit+5)/6, .65) <= bestScore) {
			break
		}
	}
	if best == nil {
		return "", fmt.Errorf("translation exceeded token limit")
	}
	for _, id := range best[1 : len(best)-1] {
		out += m.dst.piece(id)
	}
	return strings.TrimSpace(strings.ReplaceAll(strings.ToValidUTF8(out, "�"), "▁", " ")), nil
}

// Suppress a third consecutive token and repeated stretches of five tokens.
func repeatsPhrase(ids []int, id int) bool {
	n := len(ids)
	if n >= 3 && ids[n-1] == id && ids[n-2] == id {
		return true
	}
	for i := 5; i < n; i++ {
		if ids[i] == id && ids[i-1] == ids[n-1] && ids[i-2] == ids[n-2] && ids[i-3] == ids[n-3] && ids[i-4] == ids[n-4] {
			return true
		}
	}
	return false
}
