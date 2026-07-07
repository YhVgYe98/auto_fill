// Package cli parses the command-line flags and environment variables that
// configure the engine at runtime. Business-layer configuration (the plan
// itself) is NOT parsed here — it arrives on stdin, decoded by the tool
// package. This keeps cli free of any business coupling.
package cli

import (
	"flag"
	"fmt"
	"os"

	"auto_fill/internal/version"
)

// Runtime holds the engine configuration gathered from env + flags.
type Runtime struct {
	APIKey    string // HOLO_API_KEY (required to run; unused by --validate)
	ModelURL  string // HOLO_URL  (default https://api.hcompany.ai/v1)
	ModelName string // HOLO_MODEL (default holo3-1-35b-a3b)

	Headless bool // --headless
	WinW     int  // --window-w (default 1280)
	WinH     int  // --window-h (default 800)
	Validate bool // --validate: parse+validate plan, don't execute
}

const usageText = `auto_fill (` + version.Version + `) — vision-LLM web form auto-filler

A plan (JSON array of tasks) is read from stdin. The business layer that
generates the plan is a separate program (not in this repo).

Usage:
  gen-plan | auto_fill [options]        # run a plan
  gen-plan | auto_fill --validate       # check a plan without launching Chrome

Environment:
  HOLO_API_KEY  Holo API key (required to run; ignored by --validate)
  HOLO_URL      Holo API base URL (default: https://api.hcompany.ai/v1)
  HOLO_MODEL    Holo model name (default: holo3-1-35b-a3b)

Options:
  --headless       run Chrome headless (default: false, visible window)
  --window-w N     viewport width in CSS px (default: 1280)
  --window-h N     viewport height in CSS px (default: 800)
  --validate       parse and validate the plan, then exit (no browser, no API)
  -h, --help       show this help and exit
  -v, --version    print version and exit
`

// Parse reads env + flags and returns a Runtime. It exits the process on
// --help/-h, --version/-v, or (when not validating) a missing HOLO_API_KEY.
func Parse() Runtime {
	help := flag.Bool("help", false, "show help")
	helpShort := flag.Bool("h", false, "show help (short)")
	ver := flag.Bool("version", false, "print version")
	verShort := flag.Bool("v", false, "print version (short)")
	headless := flag.Bool("headless", false, "run Chrome headless")
	winW := flag.Int("window-w", 1280, "viewport width (CSS px)")
	winH := flag.Int("window-h", 800, "viewport height (CSS px)")
	validate := flag.Bool("validate", false, "parse+validate plan, don't execute")

	flag.Usage = func() { fmt.Print(usageText) }
	flag.Parse()

	if *help || *helpShort {
		fmt.Print(usageText)
		os.Exit(0)
	}
	if *ver || *verShort {
		fmt.Println(version.Version)
		os.Exit(0)
	}

	rc := Runtime{
		APIKey:    os.Getenv("HOLO_API_KEY"),
		ModelURL:  os.Getenv("HOLO_URL"),
		ModelName: os.Getenv("HOLO_MODEL"),
		Headless:  *headless,
		WinW:      *winW,
		WinH:      *winH,
		Validate:  *validate,
	}
	if rc.ModelURL == "" {
		rc.ModelURL = "https://api.hcompany.ai/v1"
	}
	if rc.ModelName == "" {
		rc.ModelName = "holo3-1-35b-a3b"
	}
	// --validate never touches the API, so the key is not required there.
	if !rc.Validate && rc.APIKey == "" {
		fmt.Fprintln(os.Stderr, "auto_fill: HOLO_API_KEY is required (or pass --validate to skip the API)")
		os.Exit(2)
	}
	return rc
}
