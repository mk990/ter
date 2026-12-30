//go:build !darwin && !windows && !linux

package audio

import (
	"context"
	"fmt"
)

func capture(ctx context.Context, emit func([]int16) error) error {
	return fmt.Errorf("microphone capture requires macOS, Linux or Windows. Use -audio with a WAV file on this platform")
}
