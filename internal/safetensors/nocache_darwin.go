//go:build darwin

package safetensors

import (
	"os"

	"golang.org/x/sys/unix"
)

// disablePageCache sets F_NOCACHE on macOS so streaming multi-GB checkpoints
// does not pollute the OS page cache and trigger memory compression.
func disablePageCache(f *os.File) {
	_, _ = unix.FcntlInt(f.Fd(), unix.F_NOCACHE, 1)
}
