package cli

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"ter/internal/asr"
	"ter/internal/audio"
	"ter/internal/language"
	"ter/internal/models"
	"ter/internal/terminal"
	"ter/internal/translate"
)

func run() error {
	beam := flag.Int("beam", 3, "translation beam width (1–5, 1 for fast greedy decoding)")
	session := flag.Bool("session", false, "keep models loaded and press Enter for each new microphone clip")
	mic := flag.Bool("mic", false, "record and translate speech (auto-detect English or Persian)")
	listen := flag.Bool("listen", false, "record and transcribe speech without translation")
	seconds := flag.Int("seconds", 15, "maximum microphone recording length (1–15 seconds)")
	setupASR := flag.Bool("setup-asr", false, "download English and Persian TinyASR models")
	audioFile := flag.String("audio", "", "transcribe a 16-bit PCM WAV file or - for stdin (up to 15 seconds)")
	from := flag.String("from", "", "spoken language for -audio, -mic or -listen (auto, en or fa)")

	setup := flag.Bool("setup", false, "download both language directions once, then exit")
	modelDir := flag.String("models", os.Getenv("TER_MODELS"), "local directory containing model files")
	raw := flag.Bool("raw", false, "keep Persian in logical order for RTL-aware terminals")
	to := flag.String("to", "", "force destination (en or fa)")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: ter [options] [text...]\nReads stdin line by line when text is omitted. Automatically translates English ↔ Persian.\nTranslation is offline. Run ter -setup once or supply local files.")
		flag.PrintDefaults()
	}
	flag.Parse()
	if *beam < 1 || *beam > 5 {
		return fmt.Errorf("-beam must be 1 through 5")
	}
	if *from == "auto" {
		*from = ""
	}
	if *from != "" && models.SpeechFiles[*from] == "" {
		return fmt.Errorf("-from must be auto, en or fa")
	}
	recording := *mic || *listen
	if *session && !recording {
		return fmt.Errorf("-session requires -mic or -listen")
	}
	if recording {
		if *mic && *listen || *setup || *setupASR || *audioFile != "" || flag.NArg() != 0 || *listen && *to != "" {
			return fmt.Errorf("use -mic [-from en|fa] [-to en|fa] or -listen [-from en|fa]")
		}
		if *seconds < 1 || *seconds > 15 {
			return fmt.Errorf("-seconds must be between 1 and 15")
		}
	} else if *audioFile != "" {
		if *setup || *setupASR || flag.NArg() != 0 {
			return fmt.Errorf("use -audio FILE [-from en|fa] with optional -to fa|en")
		}
	} else if *from != "" {
		return fmt.Errorf("-from requires -audio, -mic or -listen")
	}
	if *to != "" && *to != "fa" && *to != "en" {
		return fmt.Errorf("-to must be en or fa")
	}
	var reader io.Reader = os.Stdin
	if flag.NArg() > 0 {
		reader = strings.NewReader(strings.Join(flag.Args(), " "))
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	dir := filepath.Join(base, "ter", "tinytranslate")
	if *modelDir != "" {
		dir, err = filepath.Abs(*modelDir)
		if err != nil {
			return err
		}
	}
	if *setupASR {
		if flag.NArg() != 0 {
			return fmt.Errorf("run -setup-asr without translation text")
		}
		if err = os.MkdirAll(dir, 0700); err != nil {
			return err
		}
		for _, lang := range []string{"en", "fa"} {
			if err = models.Fetch(dir, models.SpeechFiles[lang]); err != nil {
				return err
			}
		}
		if err = models.Fetch(dir, "tinylid.bin"); err != nil {
			return err
		}
		fmt.Println("TinyASR and TinyLID models ready in", dir)
		if !*setup {
			return nil
		}
	}
	if *setup {
		if flag.NArg() != 0 {
			return fmt.Errorf("run -setup without translation text")
		}
		if err = os.MkdirAll(dir, 0700); err != nil {
			return err
		}
		for _, name := range []string{"core.ttpack", "en.ttpack", "fa.ttpack", "en_in.ttpack", "fa_out.ttpack", "fa_in.ttpack", "en_out.ttpack"} {
			if err := models.Fetch(dir, name); err != nil {
				return err
			}
		}
		fmt.Println("Local model files ready in", dir)
		return nil
	}
	translator := translate.New(dir, *beam)
	speech := speechSession{dir: dir, speech: map[string]*asr.Recognizer{}}
	out, err := os.Stdout.Stat()
	if err != nil {
		return err
	}
	visual := !*raw && out.Mode()&os.ModeCharDevice != 0

	printLine := func(line string) {
		if visual && language.Persian(line) {
			line = terminal.VisualPersian(line)
		}
		fmt.Println(line)
	}
	if recording || *audioFile != "" {
		if recording {
			langs := []string{*from}
			if *from == "" {
				langs = []string{"en", "fa"}
				if err := speech.loadDetector(); err != nil {
					return err
				}
			}
			for _, lang := range langs {
				if _, err := os.Stat(filepath.Join(dir, models.SpeechFiles[lang])); err != nil {
					return fmt.Errorf("%w (run ter -setup-asr)", err)
				}
			}
		}
		prompts := bufio.NewScanner(os.Stdin)
		for {
			if *session {
				fmt.Fprintln(os.Stderr, "Press Enter to record, or type q to quit.")
				if !prompts.Scan() {
					return prompts.Err()
				}
				if strings.TrimSpace(prompts.Text()) != "" {
					return nil
				}
			}
			var samples []float32
			if recording {
				samples, err = audio.Record(*seconds)
			} else {
				samples, err = audio.ReadWAV(*audioFile)
			}
			if err != nil {
				if *session && err == audio.ErrNoVoice {
					fmt.Fprintln(os.Stderr, err)
					continue
				}
				return err
			}
			text, lang, err := speech.transcribe(samples, *from)
			if err != nil {
				return err
			}
			target := *to
			if *mic && target == "" {
				target = language.Opposite(lang)
			}
			if target != "" && target != lang && strings.TrimSpace(text) != "" {
				text, err = translator.Translate(text, lang)
				if err != nil {
					return err
				}
			}
			printLine(text)
			if !*session {
				return nil
			}
		}
	}
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(nil, 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) == "" {
			fmt.Println(line)
			continue
		}
		src := "en"
		if *to == "en" || (*to == "" && language.Persian(line)) {
			src = "fa"
		}
		translated, err := translator.Translate(line, src)
		if err != nil {
			return err
		}
		printLine(translated)
	}
	return scanner.Err()
}

func Main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "ter:", err)
		os.Exit(1)
	}
}
