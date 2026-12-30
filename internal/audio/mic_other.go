//go:build !darwin && !windows && !linux

package audio

import (
	"fmt"
)

func Record(seconds int) ([]float32, error) {
	return nil, fmt.Errorf("microphone capture requires macOS, Linux or Windows. Use -audio with a WAV file on this platform")
}
