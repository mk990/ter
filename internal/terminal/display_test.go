package terminal

import (
	"testing"
)

func TestVisualPersian(t *testing.T) {
	if got := VisualPersian("من Go 123"); got != "Go 123 ﻦﻣ" {
		t.Errorf("got %q", got)
	}
}
