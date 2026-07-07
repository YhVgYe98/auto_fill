// Package browser wraps a go-rod browser session for vision-LLM driven web
// automation. All action methods operate on the "most current" tab (the last
// page returned by rod), so target=_blank links that open a new tab are
// followed automatically. Screenshots are archived to the session directory as
// shot-NNN.png alongside run.log.
package browser

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"auto_fill/internal/logger"

	"github.com/go-rod/rod"
	"github.com/go-rod/rod/lib/cdp"
	"github.com/go-rod/rod/lib/input"
	"github.com/go-rod/rod/lib/launcher"
	"github.com/go-rod/rod/lib/proto"
)

// waitStable tuning: every mutating action waits for the page to settle before
// returning, so the next screenshot captures a stable state for the vision LLM.
const (
	waitLoadTimeout   = 15 * time.Second       // max wait for window.onload
	waitIdleTimeout   = 10 * time.Second       // max wait for requestIdleCallback
	waitDOMStableDur  = 500 * time.Millisecond // least stable window
	waitDOMStableDiff = 0.2                    // <=20% DOM change allowed
	waitDOMStableMax  = 6 * time.Second        // overall cap for DOM stabilization
)

// Browser wraps a rod browser session.
type Browser struct {
	rod      *rod.Browser
	session  string // archive dir, defaults to logger.SessionDir()
	headless bool
	width    int
	height   int

	mu              sync.Mutex
	n               int                           // screenshot counter
	viewportApplied map[proto.TargetTargetID]bool // tabs that already had their viewport pinned
}

// Option configures a Browser at construction time.
type Option func(*Browser)

// WithHeadless toggles headless mode (default false, i.e. visible window).
func WithHeadless(v bool) Option {
	return func(b *Browser) { b.headless = v }
}

// WithSession sets the screenshot archive directory (default: log session dir).
func WithSession(dir string) Option {
	return func(b *Browser) {
		if dir != "" {
			b.session = dir
		}
	}
}

// WithWindowSize sets the initial window size in CSS pixels. Non-positive
// values are ignored, so the NewBrowser default (1280x800) applies when the
// caller (e.g. config) has no value to provide. This keeps the browser
// package as the single source of truth for its own defaults.
func WithWindowSize(w, h int) Option {
	return func(b *Browser) {
		if w > 0 {
			b.width = w
		}
		if h > 0 {
			b.height = h
		}
	}
}

// NewBrowser launches a headed Chrome instance with --force-device-scale-factor=1
// so that screenshot pixels, CSS pixels and mouse coordinates are 1:1. The
// vision LLM can therefore return coordinates that map directly onto the
// screenshot it was shown.
func NewBrowser(opts ...Option) (*Browser, error) {
	b := &Browser{
		headless:        false,
		width:           1280,
		height:          800,
		session:         logger.SessionDir(),
		viewportApplied: map[proto.TargetTargetID]bool{},
	}
	for _, o := range opts {
		o(b)
	}
	if b.session == "" {
		b.session = "."
	}

	u, err := launcher.New().
		Headless(b.headless).
		Set("force-device-scale-factor", "1").
		Set("window-size", fmt.Sprintf("%d,%d", b.width, b.height)).
		Launch()
	if err != nil {
		return nil, fmt.Errorf("launch browser: %w", err)
	}

	br := rod.New().ControlURL(u)
	if err := br.Connect(); err != nil {
		return nil, fmt.Errorf("connect browser: %w", err)
	}
	b.rod = br

	// Ensure at least one tab exists (headed Chrome usually opens one already).
	if pages, _ := b.rod.Pages(); len(pages) == 0 {
		if err := mustErr(func() { b.rod.MustPage() }); err != nil {
			return nil, fmt.Errorf("open initial page: %w", err)
		}
	}

	logger.Info("browser launched (headless=%v, window=%dx%d)", b.headless, b.width, b.height)
	return b, nil
}

// Close shuts the browser down.
func (b *Browser) Close() error {
	if b.rod == nil {
		return nil
	}
	return mustErr(func() { b.rod.MustClose() })
}

// Retry policy for the transient CDP "session not found" error. It occurs
// when a page is mid-navigation: its old target is destroyed and the cached
// SessionID goes stale before rod refreshes it. The error is transient — a
// short wait lets the new target settle — so we retry a bounded number of
// times rather than failing the whole flow.
const (
	sessionRetryAttempts = 4                      // total tries
	sessionRetryBaseWait = 500 * time.Millisecond // doubles per attempt
)

// activePage returns the front (focused) tab: the one whose
// document.visibilityState is "visible". CDP has no "get active tab" command
// (the target model carries no foreground/focused field), and Pages().Last()
// is just the last item in an unordered list — not the front tab. Capturing a
// background tab can hang Page.captureScreenshot indefinitely (background tabs
// don't produce render frames), so selecting the wrong tab here blocks the
// whole flow. The Page Visibility API is the reliable signal: Chrome guarantees
// exactly one visible tab per window, and it stays correct across tab creation,
// closure, and manual switching — so this also handles "fill tab closes, focus
// returns to the main page" with no extra logic.
//
// It retries on CDP -32001 (ErrSessionNotFound), which happens when a page is
// mid-navigation and its cached session is stale. Such errors are transient:
// waiting briefly lets the new target settle, after which the call succeeds.
func (b *Browser) activePage() (*rod.Page, error) {
	var (
		page *rod.Page
		err  error
	)
	for attempt := 1; attempt <= sessionRetryAttempts; attempt++ {
		page, err = b.activePageOnce()
		if err == nil {
			return page, nil
		}
		if !isSessionNotFoundErr(err) {
			return nil, err // non-transient: don't mask real errors
		}
		if attempt < sessionRetryAttempts {
			wait := sessionRetryBaseWait * time.Duration(1<<(attempt-1))
			logger.Debug("active page: session not found (attempt %d/%d); retrying in %s",
				attempt, sessionRetryAttempts, wait)
			time.Sleep(wait)
		}
	}
	return nil, fmt.Errorf("list pages: %w (after %d attempts)", err, sessionRetryAttempts)
}

// activePageOnce is the single-attempt implementation of activePage. It walks
// every open page and returns the first whose document.visibilityState is
// "visible" (the front tab). Tabs whose Eval fails (stale session, mid-load)
// are skipped — a dead session can't be the front tab anyway, so this also
// auto-excludes them. If no visible tab is found (rare: all background, or all
// Evals failed), it falls back to the first page in the list.
func (b *Browser) activePageOnce() (*rod.Page, error) {
	pages, err := b.rod.Pages()
	if err != nil {
		return nil, fmt.Errorf("list pages: %w", err)
	}
	var fallback *rod.Page
	for i, p := range pages {
		state, ierr := b.visibilityOf(p)
		url := "?"
		if info, ierr2 := p.Info(); ierr2 == nil {
			url = info.URL
		}
		logger.Debug("page[%d/%d] target=%s visibility=%s url=%s",
			i, len(pages), p.TargetID, state, url)
		if ierr == nil && state == "visible" {
			logger.Debug("active page: visible target=%s", p.TargetID)
			return p, nil
		}
		if fallback == nil {
			fallback = p
		}
	}
	if fallback != nil {
		logger.Debug("active page: no visible tab, falling back to target=%s", fallback.TargetID)
		return fallback, nil
	}
	return nil, fmt.Errorf("no open page")
}

// visibilityOf returns the page's document.visibilityState ("visible" or
// "hidden"), or an error if the page session is unavailable. CDP's
// Runtime.evaluate is a synchronous injection that bypasses Chrome's
// background-tab throttling, so this reads correctly even on background tabs
// (which return "hidden"). A failed Eval (stale session) lets the caller skip
// the tab — dead tabs are auto-excluded.
func (b *Browser) visibilityOf(p *rod.Page) (string, error) {
	res, err := p.Eval(`() => document.visibilityState`)
	if err != nil {
		return "", err
	}
	return res.Value.Str(), nil
}

// isSessionNotFoundErr reports whether err is (or wraps) the CDP
// -32001 "Session with given id not found." error, which rod exposes as
// cdp.ErrSessionNotFound. Such errors are transient during page navigation.
func isSessionNotFoundErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, cdp.ErrSessionNotFound) {
		return true
	}
	// Fall back to substring matching: rod wraps CDP errors with fmt.Errorf
	// ("%w") in places, but some call sites only embed the message text.
	return strings.Contains(err.Error(), cdp.ErrSessionNotFound.Message)
}

// Open navigates the active tab to url and waits for the page to settle.
func (b *Browser) Open(url string) error {
	page, err := b.activePage()
	if err != nil {
		return err
	}
	// Pin the viewport before navigating. The CDP override is per-target and
	// survives same-tab navigation, so the page loads at the configured size
	// and waitStable observes the final layout.
	if err := b.ensureViewport(page); err != nil {
		return err
	}
	if err := page.Navigate(url); err != nil {
		return fmt.Errorf("navigate: %w", err)
	}
	logger.Info("navigated to %s", url)
	b.waitStable()
	return nil
}

// Screenshot captures the current viewport and archives it as shot-NNN.png in
// the session directory. The returned bytes are the PNG shown to the vision LLM.
func (b *Browser) Screenshot() ([]byte, error) {
	page, err := b.activePage()
	if err != nil {
		return nil, err
	}
	// Guarantee the screenshot is captured at the configured viewport size.
	// --window-size alone does not reliably set the viewport (notably in
	// headless), so every screenshot re-pins it for the active tab; this also
	// covers newly opened target=_blank tabs on their first screenshot.
	if err := b.ensureViewport(page); err != nil {
		return nil, err
	}
	img, err := page.Screenshot(false, nil)
	if err != nil {
		return nil, fmt.Errorf("screenshot: %w", err)
	}

	b.mu.Lock()
	b.n++
	num := b.n
	b.mu.Unlock()

	name := fmt.Sprintf("shot-%03d.png", num)
	path := filepath.Join(b.session, name)
	if err := os.WriteFile(path, img, 0o644); err != nil {
		logger.Warn("failed to save screenshot %s: %v", path, err)
	} else {
		logger.Debug("screenshot saved: %s", path)
	}
	return img, nil
}

// ensureViewport applies a CDP Emulation.setDeviceMetricsOverride to pin the
// page's viewport to the configured width/height at device-scale-factor 1, so
// screenshot pixels, CSS pixels and mouse coordinates stay 1:1. It runs at most
// once per target (tab): the override persists for that page's lifetime,
// including across same-tab navigations. New tabs get pinned on first screenshot.
func (b *Browser) ensureViewport(page *rod.Page) error {
	id := page.TargetID
	b.mu.Lock()
	applied := b.viewportApplied[id]
	b.mu.Unlock()
	if applied {
		return nil
	}
	if err := page.SetViewport(&proto.EmulationSetDeviceMetricsOverride{
		Width:             b.width,
		Height:            b.height,
		DeviceScaleFactor: 1,
		Mobile:            false,
	}); err != nil {
		return fmt.Errorf("set viewport %dx%d: %w", b.width, b.height, err)
	}
	b.mu.Lock()
	b.viewportApplied[id] = true
	b.mu.Unlock()
	logger.Debug("viewport pinned to %dx%d for target %s", b.width, b.height, id)
	return nil
}

// PageInfo returns the active tab's URL, title and CSS viewport dimensions.
// The viewport size lets the agent validate that LLM-returned coordinates fall
// within the visible area.
func (b *Browser) PageInfo() (url, title string, w, h int, err error) {
	page, err := b.activePage()
	if err != nil {
		return
	}
	info, err := page.Info()
	if err != nil {
		err = fmt.Errorf("page info: %w", err)
		return
	}
	url, title = info.URL, info.Title

	res, err := page.Eval(`() => ({ w: innerWidth, h: innerHeight })`)
	if err != nil {
		err = fmt.Errorf("eval viewport: %w", err)
		return
	}
	w = res.Value.Get("w").Int()
	h = res.Value.Get("h").Int()
	return
}

// Height returns the configured viewport height in CSS pixels. It is the
// fallback for scroll distance math when PageInfo's live innerHeight read
// fails: ensureViewport has already pinned the tab to this size, so it is the
// closest available estimate of the real viewport (rather than a hard-coded
// number that may not match the user's --window-h).
func (b *Browser) Height() int { return b.height }

// Click moves the mouse to (x,y) and single-clicks the left button.
func (b *Browser) Click(x, y float64) error {
	page, err := b.activePage()
	if err != nil {
		return err
	}
	if err := page.Mouse.MoveTo(proto.Point{X: x, Y: y}); err != nil {
		return fmt.Errorf("move mouse: %w", err)
	}
	if err := page.Mouse.Click(proto.InputMouseButtonLeft, 1); err != nil {
		return fmt.Errorf("click: %w", err)
	}
	logger.Debug("click at (%.0f,%.0f)", x, y)
	b.waitStable()
	return nil
}

// TypeAt clicks (x,y) to focus an input, clears any existing value via
// select-all + delete, then types text into it.
func (b *Browser) TypeAt(x, y float64, text string) error {
	page, err := b.activePage()
	if err != nil {
		return err
	}
	if err := page.Mouse.MoveTo(proto.Point{X: x, Y: y}); err != nil {
		return fmt.Errorf("move mouse: %w", err)
	}
	if err := page.Mouse.Click(proto.InputMouseButtonLeft, 1); err != nil {
		return fmt.Errorf("click: %w", err)
	}

	// Select all then delete, so we replace rather than append.
	mod := input.ControlLeft
	if runtime.GOOS == "darwin" {
		mod = input.MetaLeft
	}
	if err := page.KeyActions().Press(mod).Type(input.KeyA).Do(); err != nil {
		logger.Debug("select-all failed: %v", err)
	}
	if err := page.Keyboard.Type(input.Backspace); err != nil {
		logger.Debug("clear failed: %v", err)
	}

	if err := page.InsertText(text); err != nil {
		return fmt.Errorf("type: %w", err)
	}
	logger.Debug("typed %q at (%.0f,%.0f)", text, x, y)
	b.waitStable()
	return nil
}

// Scroll moves the mouse to (x,y) and scrolls by the relative offset (dx,dy).
// Positive dy scrolls down, positive dx scrolls right.
func (b *Browser) Scroll(x, y, dx, dy float64) error {
	page, err := b.activePage()
	if err != nil {
		return err
	}
	if err := page.Mouse.MoveTo(proto.Point{X: x, Y: y}); err != nil {
		return fmt.Errorf("move mouse: %w", err)
	}
	if err := page.Mouse.Scroll(dx, dy, 10); err != nil {
		return fmt.Errorf("scroll: %w", err)
	}
	logger.Debug("scroll at (%.0f,%.0f) by (%.0f,%.0f)", x, y, dx, dy)
	b.waitStable()
	return nil
}

// waitStable waits for the active tab to reach a stable state: load complete,
// network idle, and DOM mutations settled. Failures are logged but not
// propagated — the triggering action already succeeded, and an SPA may never
// fire some of these events.
func (b *Browser) waitStable() {
	page, err := b.activePage()
	if err != nil {
		return
	}
	if err := page.Timeout(waitLoadTimeout).WaitLoad(); err != nil {
		logger.Debug("waitLoad: %v", err)
	}
	if err := page.WaitIdle(waitIdleTimeout); err != nil {
		logger.Debug("waitIdle: %v", err)
	}
	if err := page.Timeout(waitDOMStableMax).WaitDOMStable(waitDOMStableDur, waitDOMStableDiff); err != nil {
		logger.Debug("waitDOMStable: %v", err)
	}
}

// mustErr runs a rod Must* function and converts a panic into an error.
func mustErr(fn func()) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("rod: %v", r)
		}
	}()
	fn()
	return nil
}
