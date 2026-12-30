# ter

Offline English ↔ Persian translation and speech recognition. Choose the executable
in `dist` for your OS and CPU. Use `amd64` for Intel and AMD and `arm64` for
Apple silicon and ARM64 PCs. Examples assume the executable has been renamed
to `ter` (`ter.exe` on Windows) and added to PATH.

## Setup

```sh
ter -setup -setup-asr
```

Setup downloads TinyTranslate, TinyASR and TinyLID models into the user cache. Run
`-setup` alone for text or `-setup-asr` alone for transcription. Set
`TER_MODELS` or pass `-models DIR` to use a different directory. You can copy the
uncompressed model files between platforms. No audio or text is uploaded.

## Usage

```sh
ter "How are you?"
ter "سلام"
ter -mic
ter -mic -session
ter -listen -session
ter -audio recording.wav
ter -beam 1 "Hello"
ter -mic -from fa -seconds 8
ter -listen -from en
ter -audio recording.wav -from fa
ter -audio recording.wav -from en -to fa
```

Text input detects the language. With no arguments, ter translates stdin one
line at a time. Use `-raw` in terminals that already render right-to-left text.

Translation defaults to beam search with three candidates and repetition
control. Use `-beam 1` for faster greedy decoding, or `-beam 2` through
`-beam 5` to compare alternatives. Wider beams require more processing time.

`-mic` translates speech into the other language. `-listen` only transcribes.
Both use the default microphone. Capture stops after about 800 ms of quiet
following speech or at the maximum duration (15 seconds by default). Set
`-seconds 1` through `-seconds 15` to change this limit. The energy-based
detector can mistake sustained noise for speech or miss a quiet speaker.
Audio stays in memory. Recognition starts after recording ends.

Add `-session` to either microphone command to reuse loaded models. Press Enter
for each recording and type `q` then Enter to quit. Each recording gets a fresh
language decision. Models stay loaded until the process exits. Stdin text mode
also caches both translation directions and shares the core weights.

Speech input defaults to `-from auto` for microphone and WAV files.
TinyLID compares English and Persian. If `tinylid.bin` is missing, ter checks
the script of the bilingual Persian model's transcript and runs English
recognition for Latin text. This fallback can be slower and less reliable on
short or mixed-language speech. Force `-from en` or `-from fa` to skip detection.

Use 16-bit PCM WAV, mono or stereo, 8–96 kHz, 0.2–15 seconds.
Use `-audio -` to read WAV data from stdin. Files are transcribed by default.
Add `-to en` or `-to fa` to translate into that language.

## Microphone requirements

- macOS uses Core Audio. Allow microphone access for your terminal.
- Windows uses WinMM. Enable microphone access for desktop applications.
- Linux builds target glibc and use the default ALSA input. Install the ALSA
  runtime providing `libasound.so.2` and configure a default capture device.
  PipeWire and PulseAudio can supply this through their ALSA plugins.

## Project layout

```text
cmd/ter/             CLI entry point
internal/
  cli/               Flags, command dispatch and speech sessions
  translate/         TinyTranslate models, tokenizer and translation sessions
  asr/               TinyASR features, encoders and speech decoder
  audio/             WAV input, microphone capture and pause detection
  language/          TinyLID and English/Persian language selection
  models/            Model downloads and cache checks
  tensor/            Shared math and parallel processing
  terminal/          Persian terminal rendering
dist/                Release binaries
```

Tests live beside the code they exercise. The root `main.go` forwards to the
same CLI so existing `go install .` and `go run .` commands still work.

## Build

Run `go build ./cmd/ter` for the current system or `./build.sh` in a POSIX shell to
cross-compile the six release binaries with CGO disabled. Run `go test ./...`
to test the Go code. Tests that require trained models use local cache files
when available. No test records microphone input.

The Go inference code targets the model formats from
[TinyTranslate](https://github.com/dkaraush/tinytranslate) and
[TinyASR](https://github.com/dkaraush/tinyasr). Both upstream projects use
Apache-2.0. The macOS and Linux microphone bindings use
[purego](https://github.com/ebitengine/purego).
