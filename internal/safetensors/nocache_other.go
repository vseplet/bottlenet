//go:build !darwin

package safetensors

import "os"

func disablePageCache(*os.File) {}
