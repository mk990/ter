package translate

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/mk990/ter/internal/models"
	"github.com/mk990/ter/internal/tensor"
)

type weights map[string]tensor.Vector
type vocabulary struct {
	words   []string
	scores  tensor.Vector
	ids     map[string]int
	longest int
}

func (w weights) mul(k string, x tensor.Vector) tensor.Vector { return tensor.Weights(w).Mul(k, x) }

// TTPACK03 stores half-precision scales in separate low and high byte arrays,
// one scale per 64 weights. Q3 stores sign and magnitude in three bit planes.
func unpack(t byte, n int, b []byte) tensor.Vector {
	if n <= 0 || n > len(b)*4 {
		panic("bad tensor size")
	}
	v := make(tensor.Vector, n)
	if t == 1 {
		for i := range v {
			v[i] = tensor.Half(binary.LittleEndian.Uint16(b[2*i:]))
		}
		return v
	}
	lut := tensor.Vector{-1, 0, 0, 1}
	if t == 5 {
		lut[2] = tensor.Half(binary.LittleEndian.Uint16(b))
		lut[1] = -lut[2]
		b = b[2:]
	}
	if n%64 != 0 {
		panic("incomplete quantization group")
	}
	groups := n / 64
	d := b[2*groups:]
	for j := 0; j < groups; j++ {
		scale := tensor.Half(uint16(b[j]) | uint16(b[j+groups])<<8)
		for i := j * 64; i < (j+1)*64; i++ {
			switch t {
			case 3:
				v[i] = (float32(d[i/2]>>(4*(i%2))&15) - 7) * scale
			case 4:
				k := i / 8
				bit := byte(1 << (i % 8))
				a := float32(.5)
				if d[k+n/8]&bit != 0 {
					a++
				}
				if d[k+n/4]&bit != 0 {
					a += 2
				}
				if d[k]&bit != 0 {
					a = -a
				}
				v[i] = a * scale
			case 5:
				v[i] = lut[d[i/4]>>(2*(i%4))&3] * scale
			default:
				panic("unsupported encoding")
			}
		}
	}
	return v
}

func (w weights) load(path, prefix string) (voc vocabulary, err error) {
	b, err := models.Read(path)
	if err != nil {
		return voc, err
	}
	defer func() {
		if x := recover(); x != nil {
			err = fmt.Errorf("invalid pack %s: %v", path, x)
		}
	}()
	if string(b[:8]) != "TTPACK03" {
		return voc, fmt.Errorf("unsupported pack %s", path)
	}
	b = b[51+int(b[10]):]
	take := func(n int) []byte { x := b[:n]; b = b[n:]; return x }
	u32 := func() int { return int(binary.LittleEndian.Uint32(take(4))) }
	str := func() string { return string(take(int(binary.LittleEndian.Uint16(take(2))))) }
	count, nt := u32(), u32()
	voc.ids = map[string]int{}
	for i := 0; i < count; i++ {
		s := str()
		voc.words = append(voc.words, s)
		voc.scores = append(voc.scores, math.Float32frombits(uint32(u32())))
		if voc.scores[i] < 0 {
			voc.ids[s] = i
			if len(s) > voc.longest {
				voc.longest = len(s)
			}
		}
	}
	for i := 0; i < nt; i++ {
		name := strings.TrimSuffix(str(), ".weight")
		kind := take(3)
		n := u32() * u32()
		data := take(int(binary.LittleEndian.Uint64(take(8))))
		w[prefix+name] = unpack(kind[0], n, data)
	}
	return voc, nil
}

const byteBase = 119

func (v vocabulary) piece(id int) string {
	if id >= byteBase && id < byteBase+256 {
		return string([]byte{byte(id - byteBase)})
	}
	return v.words[id]
}

// Find the highest-scoring unigram segmentation, falling back to UTF-8 bytes.
func (v vocabulary) encode(s string) []int {
	s = "▁" + strings.Join(strings.Fields(s), "▁")
	score := make(tensor.Vector, len(s)+1)
	prev := make([]int, len(score))
	ids := make([]int, len(score))
	for i := 1; i < len(score); i++ {
		score[i] = -1e30
	}
	for i := range s {
		_, size := utf8.DecodeRuneInString(s[i:])
		for j := i + size; j <= len(s) && j-i <= v.longest; j++ {
			id, ok := v.ids[s[i:j]]
			cost := float32(-30)
			if ok {
				cost = v.scores[id]
			} else if j == i+size {
				id = 3
			} else {
				continue
			}
			if score[i]+cost > score[j] {
				score[j] = score[i] + cost
				prev[j] = i
				ids[j] = id
			}
		}
	}
	out := []int{2}
	for i := len(s); i > 0; i = prev[i] {
		if ids[i] == 3 {
			for k := i - 1; k >= prev[i]; k-- {
				out = append(out, byteBase+int(s[k]))
			}
		} else {
			out = append(out, ids[i])
		}
	}
	out = append(out, 1)
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return out
}

// Byte fallback can span several decoding steps. While a rune is incomplete,
// only its legal continuation bytes may follow, including before EOS.
func maskInvalidBytes(logits tensor.Vector, ids []int) {
	var buf [4]byte
	pending := 0
	for i := len(ids) - 1; i >= 0 && pending < 3; i-- {
		b := ids[i] - byteBase
		if b < 0 || b > 255 {
			break
		}
		pending++
		if utf8.RuneStart(byte(b)) {
			break
		}
	}
	for i, id := range ids[len(ids)-pending:] {
		buf[i] = byte(id - byteBase)
	}
	if pending == 0 || utf8.FullRune(buf[:pending]) {
		for b := 128; b < 256; b++ {
			if b < 194 || b > 244 {
				logits[byteBase+b] = float32(math.Inf(-1))
			}
		}
		return
	}
	for i := range logits {
		b := i - byteBase
		if b >= 128 && b <= 191 {
			buf[pending] = byte(b)
			candidate := buf[:pending+1]
			if !utf8.FullRune(candidate) {
				continue
			}
			if _, size := utf8.DecodeRune(candidate); size > 1 {
				continue
			}
		}
		logits[i] = float32(math.Inf(-1))
	}
}
