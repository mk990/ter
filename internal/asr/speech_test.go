package asr

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mk990/ter/internal/audio"
	"github.com/mk990/ter/internal/models"
	"github.com/mk990/ter/internal/tensor"
)

func TestSpeechFeatures(t *testing.T) {
	b := make([]byte, 44+32000)
	copy(b, "RIFF")
	binary.LittleEndian.PutUint32(b[4:], uint32(len(b)-8))
	copy(b[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(b[16:], 16)
	binary.LittleEndian.PutUint16(b[20:], 1)
	binary.LittleEndian.PutUint16(b[22:], 2)
	binary.LittleEndian.PutUint32(b[24:], 8000)
	binary.LittleEndian.PutUint32(b[28:], 32000)
	binary.LittleEndian.PutUint16(b[32:], 4)
	binary.LittleEndian.PutUint16(b[34:], 16)
	copy(b[36:], "data")
	binary.LittleEndian.PutUint32(b[40:], 32000)
	for j := 0; j < 8000; j++ {
		v := uint16(int16(25000 * math.Sin(2*math.Pi*440*float64(j)/8000)))
		binary.LittleEndian.PutUint16(b[44+j*4:], v)
		binary.LittleEndian.PutUint16(b[46+j*4:], v)
	}
	x, e := audio.WAVSamples(b)
	if e != nil || len(x) != 16000 {
		t.Fatal(len(x), e)
	}
	y := features(x)
	if len(y) != 100 || len(y[0]) != 80 {
		t.Fatal("bad feature dimensions")
	}
	if peak := tensor.Argmax(y[50], 0); peak < 13 || peak > 16 {
		t.Fatal("440Hz peak", peak)
	}
	if _, e = audio.WAVSamples(b[:100]); e == nil {
		t.Fatal("accepted truncated WAV")
	}
}

// A one-layer Zipformer with a constant output bias exercises the inference
// plumbing without relying on network access or trained speech weights.
func speechFixture(lang, piece string) []byte {
	var b bytes.Buffer
	u := func(n int) { binary.Write(&b, binary.LittleEndian, uint32(n)) }
	str := func(s string) { binary.Write(&b, binary.LittleEndian, uint16(len(s))); b.WriteString(s) }
	align := func() {
		for b.Len()%4 != 0 {
			b.WriteByte(0)
		}
	}
	b.WriteString("TZF5")
	cfg := map[string]int{"n_langs": 1, "context": 1, "shared": 2, "n_stacks": 1, "encoder_dim.0": 4, "downsampling_factor.0": 1, "num_encoder_layers.0": 1, "num_heads.0": 1, "query_head_dim.0": 2, "pos_head_dim.0": 2, "pos_dim": 4}
	u(len(cfg))
	for k, v := range cfg {
		str(k)
		u(v)
	}
	u(1)
	str("lang.0")
	str(lang)
	w := map[string]int{"lang_embed.weight": 4, "encoder.downsample_output.bias": 2, "decoder.embedding.weight": 8, "decoder.conv.weight": 16, "joiner.output_linear.bias": 2}
	linear := func(k string, in, out int) { w[k+".weight"] = in * out }
	norm := func(k string) { w[k+".log_scale"] = 1; w[k+".bias"] = 4 }
	const p = "encoder_embed."
	linear(p+"conv.0", 9, 1)
	linear(p+"conv.4", 9, 1)
	linear(p+"conv.7", 9, 1)
	w[p+"convnext.depthwise_conv.weight"] = 49
	w[p+"convnext.depthwise_conv.bias"] = 1
	linear(p+"convnext.pointwise_conv1", 1, 1)
	linear(p+"convnext.pointwise_conv2", 1, 1)
	linear(p+"out", 19, 4)
	norm(p + "out_norm")
	const k = "encoder.encoders.0.layers.0."
	linear(k+"self_attn_weights.in_proj", 4, 6)
	linear(k+"self_attn_weights.linear_pos", 4, 2)
	for _, s := range []string{"feed_forward1", "feed_forward2", "feed_forward3", "self_attn1", "self_attn2", "nonlin_attention", "conv_module1", "conv_module2"} {
		prefix := k + s + "."
		n := 4
		if s == "nonlin_attention" {
			n = 12
		}
		if s[:4] == "conv" {
			n = 8
			q := prefix + "depthwise_conv."
			w[q+"causal_conv.weight"] = 8
			w[q+"causal_conv.bias"] = 4
			w[q+"chunkwise_conv.weight"] = 12
			w[q+"chunkwise_conv.bias"] = 4
			w[q+"chunkwise_conv_scale"] = 24
		}
		linear(prefix+"in_proj", 4, n)
		linear(prefix+"out_proj", 4, 4)
	}
	norm(k + "norm")
	w[k+"bypass.bypass_scale"] = 4
	w[k+"bypass_mid.bypass_scale"] = 4
	linear("joiner.encoder_proj", 4, 4)
	linear("joiner.decoder_proj", 4, 4)
	linear("joiner.output_linear", 4, 2)
	u(len(w) + 1)
	for key, n := range w {
		str(key)
		b.WriteByte(0)
		b.WriteByte(2)
		rows := 1
		if key == "decoder.embedding.weight" {
			rows = 2
		}
		u(rows)
		u(n / rows)
		align()
		for i := 0; i < n; i++ {
			v := float32(0)
			if key == "joiner.output_linear.bias" && i == 1 || key == p+"out_norm.bias" || key == k+"norm.bias" {
				v = 1
			}
			u(int(math.Float32bits(v)))
		}
	}
	str("quant")
	b.Write([]byte{1, 2})
	u(1)
	u(3)
	b.WriteByte(4)
	u(4)
	b.WriteByte(1)
	align()
	b.Write([]byte{0x78, 0x89})
	align()
	b.Write([]byte{0, 0x3c})
	u(2)
	str("")
	str("▁" + piece)
	return b.Bytes()
}

func TestSpeechPipeline(t *testing.T) {
	for lang, piece := range map[string]string{"en": "test", "fa": "سلام"} {
		b := speechFixture(lang, piece)
		m, e := Parse(b, lang)
		if e != nil {
			t.Fatal(e)
		}
		if v := m.Weights["quant"]; v[0] != 0 || v[1] != -1 || v[2] != 1 {
			t.Fatal(v)
		}
		path := filepath.Join(t.TempDir(), models.SpeechFiles[lang])
		if e = os.WriteFile(path, b, 0600); e != nil {
			t.Fatal(e)
		}
		got, e := recognize(path, lang, make(tensor.Vector, 3200))
		if e != nil || got == "" {
			t.Fatal(got, e)
		}
		for _, s := range strings.Fields(got) {
			if s != piece {
				t.Fatal(got)
			}
		}
		if _, e = Parse(b[:len(b)-2], lang); e == nil {
			t.Fatal("accepted truncated model")
		}
	}
}

func TestCachedASR(t *testing.T) {
	dir := os.Getenv("TER_MODELS")
	if dir == "" {
		base, e := os.UserCacheDir()
		if e != nil {
			t.Skip(e)
		}
		dir = filepath.Join(base, "ter", "tinytranslate")
	}
	for lang, name := range models.SpeechFiles {
		t.Run(lang, func(t *testing.T) {
			path := filepath.Join(dir, name)
			if _, e := os.Stat(path); os.IsNotExist(e) {
				t.Skip("no cached speech model")
			}
			if _, e := recognize(path, lang, make(tensor.Vector, 8000)); e != nil {
				t.Fatal(e)
			}
		})
	}
}
