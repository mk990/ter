package language

import (
	"unicode"
)

func Opposite(lang string) string {
	if lang == "fa" {
		return "en"
	}
	return "fa"
}

func Script(s string) string {
	fa, en := 0, 0
	for _, c := range s {
		if unicode.IsLetter(c) {
			if unicode.In(c, unicode.Arabic) {
				fa++
			} else if unicode.In(c, unicode.Latin) {
				en++
			}
		}
	}
	if fa > en {
		return "fa"
	}
	return "en"
}

func Persian(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) && unicode.In(r, unicode.Arabic) {
			return true
		}
	}
	return false
}
