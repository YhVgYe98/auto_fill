//go:build smoke

package browser

import (
	"bytes"
	"image/png"
	"testing"

	"auto_fill/internal/logger"
)

// Regression (smoke, needs Chrome): the real NewBrowser -> Open -> Screenshot
// code path (no manual SetViewport) must produce a screenshot at the configured
// size. Before the fix, --window-size alone left the viewport at 1280x800.
// Run: go test -tags=smoke -run TestScreenshotConfiguredSize -v ./internal/browser/
func TestScreenshotConfiguredSize(t *testing.T) {
	if err := logger.Init(); err != nil {
		t.Fatalf("logger: %v", err)
	}
	defer logger.Close()

	b, err := NewBrowser(WithHeadless(true), WithWindowSize(1920, 1080))
	if err != nil {
		t.Fatalf("NewBrowser: %v", err)
	}
	defer b.Close()

	if err := b.Open("about:blank"); err != nil {
		t.Fatalf("Open: %v", err)
	}

	_, _, w, h, err := b.PageInfo()
	if err != nil {
		t.Fatalf("PageInfo: %v", err)
	}
	if w != 1920 || h != 1080 {
		t.Errorf("viewport = %dx%d, want 1920x1080", w, h)
	}

	img, err := b.Screenshot()
	if err != nil {
		t.Fatalf("Screenshot: %v", err)
	}
	pc, err := png.DecodeConfig(bytes.NewReader(img))
	if err != nil {
		t.Fatalf("decode png: %v", err)
	}
	if pc.Width != 1920 || pc.Height != 1080 {
		t.Errorf("screenshot = %dx%d, want 1920x1080", pc.Width, pc.Height)
	}
	t.Logf("viewport=%dx%d, screenshot=%dx%d", w, h, pc.Width, pc.Height)
}
