//go:build smoke

// Smoke test for the Holo element-localization API. Excluded from normal
// `go test` runs; enable with:
//
//	go test -tags=smoke -run TestSmokeLocate -v ./internal/holo/
//
// It makes a real (billable, rate-limited) API call using credentials from the
// environment (HOLO_API_KEY / HOLO_URL / HOLO_MODEL). The test draws a white
// image with a red rectangle at a known location and asks the model to locate
// "the red rectangle", then checks the returned pixel coordinate lands inside
// the rectangle. It serves as an env/credential health probe before a real run.
package holo_test

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"testing"
	"time"

	"auto_fill/internal/holo"
)

func TestSmokeLocate(t *testing.T) {
	apiKey := os.Getenv("HOLO_API_KEY")
	if apiKey == "" {
		t.Skip("HOLO_API_KEY not set; skipping live API smoke test")
	}
	modelURL := os.Getenv("HOLO_URL")
	if modelURL == "" {
		modelURL = "https://api.hcompany.ai/v1"
	}
	modelName := os.Getenv("HOLO_MODEL")
	if modelName == "" {
		modelName = "holo3-1-35b-a3b"
	}

	// Draw a 500x400 white image with a red rectangle centered at (400, 270).
	const w, h = 500, 400
	rect := image.Rect(330, 230, 470, 310) // x0,y0,x1,y1
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x >= rect.Min.X && x < rect.Max.X && y >= rect.Min.Y && y < rect.Max.Y {
				img.Set(x, y, color.RGBA{R: 220, G: 30, B: 30, A: 255})
			} else {
				img.Set(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}

	c := holo.New(apiKey, modelURL, modelName)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	pt, err := c.Locate(ctx, buf.Bytes(), "the red rectangle")
	if err != nil {
		t.Fatalf("Locate: %v", err)
	}

	t.Logf("model=%s returned pixel (%d, %d); red rect is %s",
		modelName, pt.X, pt.Y, rect)

	// The click position should land inside (or very near) the red rectangle.
	if pt.X < rect.Min.X-15 || pt.X > rect.Max.X+15 || pt.Y < rect.Min.Y-15 || pt.Y > rect.Max.Y+15 {
		t.Errorf("returned point (%d,%d) is outside the red rectangle %s", pt.X, pt.Y, rect)
	}
}
