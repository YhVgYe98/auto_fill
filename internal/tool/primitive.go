// Package tool is the execution engine for a plan of web-automation tasks.
//
// It is split across three files by layer:
//   - primitive.go (this file): the engine layer. Tool holds a holo vision
//     client and a browser session; its non-exported primitives drive
//     perceive-act cycles (screenshot -> Holo locate/check/findOrSkip ->
//     browser click/type/scroll) and never know about the Task type.
//   - registry.go: the extension layer. It defines the per-task Func names,
//     Opts structs, and handler/validator functions, and registers them in a
//     name->entry map. Adding a task touches only that file (plus a primitive
//     here).
//   - task.go: the framework layer. Task{Func,Opts}, ParseTasks, Validate and
//     Run are generic over the registry — they dispatch by name and contain no
//     per-task logic, so they stay stable as tasks are added.
//
// A plan is a JSON array of Task objects (see task.example.json); the business
// layer (a separate program, not in this repo) generates it and pipes it on
// stdin. main decodes it and loops Run over each task.
package tool

import (
	"context"
	"fmt"
	"time"

	"auto_fill/internal/browser"
	"auto_fill/internal/holo"
	"auto_fill/internal/logger"
)

// Tool drives a browser session using a Holo vision client to locate elements
// by natural-language description. It is safe for sequential use; concurrent
// use of the same Tool is not, because each action targets the single active
// tab and waits for it to settle.
type Tool struct {
	holo *holo.Client
	b    *browser.Browser
}

// New returns a Tool over the given holo client and browser session. Both are
// required; the Tool does not take ownership of either (the caller is still
// responsible for closing the browser, etc.).
func New(h *holo.Client, b *browser.Browser) *Tool {
	return &Tool{holo: h, b: b}
}

// screenshot captures the current viewport. It is the shared front half of
// locate, check and findOrSkip: the bytes returned here are exactly the ones
// shown to the Holo model, so the model's coordinates map directly onto the
// viewport (the browser runs at device-pixel-ratio 1 and Holo scales its
// [0,1000] output back to the screenshot's real dimensions).
func (t *Tool) screenshot() ([]byte, error) {
	img, err := t.b.Screenshot()
	if err != nil {
		return nil, fmt.Errorf("tool: screenshot: %w", err)
	}
	return img, nil
}

// open navigates the active tab to url and waits for the page to settle. It is
// the engine backing of the Open task; the url comes from the plan (emitted by
// the business layer), so the engine never hardcodes a target site.
func (t *Tool) open(url string) error {
	if err := t.b.Open(url); err != nil {
		return fmt.Errorf("tool: open %q: %w", url, err)
	}
	logger.Info("opened %s", url)
	return nil
}

// clickButton locates the element described by desc via the Holo model and
// left-clicks it.
func (t *Tool) clickButton(ctx context.Context, desc string) error {
	pt, err := t.locate(ctx, desc)
	if err != nil {
		return err
	}
	if err := t.b.Click(float64(pt.X), float64(pt.Y)); err != nil {
		return fmt.Errorf("tool: click %q: %w", desc, err)
	}
	logger.Info("clicked %q at (%d,%d)", desc, pt.X, pt.Y)
	return nil
}

// inputText locates the input element described by desc, clears any existing
// value, and types text into it. text may contain non-ASCII such as CJK.
func (t *Tool) inputText(ctx context.Context, desc, text string) error {
	pt, err := t.locate(ctx, desc)
	if err != nil {
		return err
	}
	if err := t.b.TypeAt(float64(pt.X), float64(pt.Y), text); err != nil {
		return fmt.Errorf("tool: input into %q: %w", desc, err)
	}
	logger.Info("input %q into %q at (%d,%d)", text, desc, pt.X, pt.Y)
	return nil
}

// waitBackoff is the hard-coded schedule of waits performed before each
// condition check in wait. There is no immediate first check — wait waits
// first, then checks. Intentionally not configurable: the backoff shape is an
// operational concern, not a per-task parameter.
var waitBackoff = []time.Duration{
	10 * time.Second,
	20 * time.Second,
	30 * time.Second,
	40 * time.Second,
}

// Scroll/select tuning. dy is per-mille of the viewport height [0,1000] (the
// same normalized unit Holo uses for coordinates), so it scales with any
// configured window size. Precision is unnecessary because every scroll is
// followed by a fresh screenshot.
const (
	defaultScrollDyPerMille = 800 // page scroll: 80%, overlap so context isn't lost
	defaultSelectDyPerMille = 250 // dropdown scroll: ~25%, lists show few items
	maxDropdownIterations   = 8   // bound the find-or-scroll loop
)

// wait checks whether condition holds in the current viewport, waiting on the
// hard-coded schedule (10s,20s,30s,40s) before each check until it holds or the
// schedule is exhausted. A canceled context aborts the current wait promptly.
func (t *Tool) wait(ctx context.Context, condition string) error {
	for i := 0; i < len(waitBackoff); i++ {
		w := waitBackoff[i]
		logger.Debug("condition %q: waiting %s before check (%d/%d)",
			condition, w, i+1, len(waitBackoff))
		if err := sleepCtx(ctx, w); err != nil {
			return err
		}
		ok, err := t.check(ctx, condition)
		if err != nil {
			return err
		}
		if ok {
			logger.Info("condition %q met after %d check(s)", condition, i+1)
			return nil
		}
	}
	return fmt.Errorf("tool: condition %q not met after %d checks", condition, len(waitBackoff))
}

// scrollPage locates a blank area of the page (desc, defaulting to a generic
// "blank area" when empty) and scrolls down by dyPerMille per-mille of the
// viewport height via mouse wheel. Scrolling on a blank area scrolls the page
// body rather than an inner container. dyPerMille <= 0 uses the default.
func (t *Tool) scrollPage(ctx context.Context, desc string, dyPerMille int) error {
	if desc == "" {
		desc = "页面空白区域"
	}
	if dyPerMille <= 0 {
		dyPerMille = defaultScrollDyPerMille
	}
	pt, err := t.locate(ctx, desc)
	if err != nil {
		return err
	}
	_, _, _, vh, err := t.b.PageInfo()
	if err != nil || vh <= 0 {
		fallback := t.b.Height()
		logger.Warn("scroll page: viewport read failed (err=%v, innerHeight=%d); using configured height %d",
			err, vh, fallback)
		vh = fallback
	}
	dy := float64(dyPerMille) / 1000.0 * float64(vh)
	if err := t.b.Scroll(float64(pt.X), float64(pt.Y), 0, dy); err != nil {
		return fmt.Errorf("tool: scroll page: %w", err)
	}
	logger.Info("scrolled page at (%d,%d) by dy=%.0f (dy=%d/1000, vh=%d)", pt.X, pt.Y, dy, dyPerMille, vh)
	return nil
}

// selectDropdown opens the dropdown described by dropdownDesc and selects the
// item matching itemDesc via a bounded perceive-act loop (FindOrSkip: presence
// + coordinate in one model call per iteration):
//  1. Locate the dropdown and click it to open the list.
//  2. FindOrSkip the matching item: found=true -> click its coordinate.
//  3. Not found -> scroll the list just below the trigger and retry.
//
// dyPerMille is the per-iteration scroll distance in per-mille of the viewport
// height [0,1000] (overridable because dropdown lengths vary); <=0 uses the
// default. Returns nil once the item is clicked, or an error if not found
// within maxDropdownIterations.
func (t *Tool) selectDropdown(ctx context.Context, dropdownDesc, itemDesc string, dyPerMille int) error {
	p, err := t.locate(ctx, dropdownDesc)
	if err != nil {
		return err
	}
	if err := t.b.Click(float64(p.X), float64(p.Y)); err != nil {
		return fmt.Errorf("tool: open dropdown %q: %w", dropdownDesc, err)
	}
	logger.Info("opened dropdown %q at (%d,%d)", dropdownDesc, p.X, p.Y)

	if dyPerMille <= 0 {
		dyPerMille = defaultSelectDyPerMille
	}
	_, _, _, vh, err := t.b.PageInfo()
	if err != nil || vh <= 0 {
		fallback := t.b.Height()
		logger.Warn("select dropdown: viewport read failed (err=%v, innerHeight=%d); using configured height %d",
			err, vh, fallback)
		vh = fallback
	}
	dyPx := float64(dyPerMille) / 1000.0 * float64(vh)

	target := "下拉菜单中匹配「" + itemDesc + "」的选项"

	for i := 1; i <= maxDropdownIterations; i++ {
		found, q, err := t.findOrSkip(ctx, target)
		if err != nil {
			return err
		}
		if found {
			if err := t.b.Click(float64(q.X), float64(q.Y)); err != nil {
				return fmt.Errorf("tool: select %q: %w", itemDesc, err)
			}
			logger.Info("selected %q from %q at (%d,%d) after %d iteration(s)",
				itemDesc, dropdownDesc, q.X, q.Y, i)
			return nil
		}
		scrollX := float64(p.X)
		scrollY := float64(p.Y) + dyPx/2
		if err := t.b.Scroll(scrollX, scrollY, 0, dyPx); err != nil {
			return fmt.Errorf("tool: scroll dropdown %q: %w", dropdownDesc, err)
		}
		logger.Debug("dropdown %q: %q not visible, scrolled list by dy=%.0f (iter %d/%d)",
			dropdownDesc, itemDesc, dyPx, i, maxDropdownIterations)
	}
	return fmt.Errorf("tool: item %q not found in dropdown %q after %d iterations",
		itemDesc, dropdownDesc, maxDropdownIterations)
}

// locate captures a screenshot and asks the Holo model to find the element
// described by desc, returning its pixel coordinate.
func (t *Tool) locate(ctx context.Context, desc string) (holo.Point, error) {
	img, err := t.screenshot()
	if err != nil {
		return holo.Point{}, err
	}
	pt, err := t.holo.Locate(ctx, img, desc)
	if err != nil {
		return holo.Point{}, fmt.Errorf("tool: locate %q: %w", desc, err)
	}
	return pt, nil
}

// check captures a screenshot and asks the Holo model whether condition holds.
func (t *Tool) check(ctx context.Context, condition string) (bool, error) {
	img, err := t.screenshot()
	if err != nil {
		return false, err
	}
	ok, err := t.holo.Check(ctx, img, condition)
	if err != nil {
		return false, fmt.Errorf("tool: check %q: %w", condition, err)
	}
	return ok, nil
}

// findOrSkip captures a screenshot and asks the Holo model whether target is
// visible and, if so, where. found is authoritative; on a miss the Point is
// zero and ignored.
func (t *Tool) findOrSkip(ctx context.Context, target string) (bool, holo.Point, error) {
	img, err := t.screenshot()
	if err != nil {
		return false, holo.Point{}, err
	}
	found, pt, err := t.holo.FindOrSkip(ctx, img, target)
	if err != nil {
		return false, holo.Point{}, fmt.Errorf("tool: find %q: %w", target, err)
	}
	return found, pt, nil
}

// sleepCtx sleeps for d, returning early with an error if ctx is canceled. It
// lets wait abort a long backoff promptly when the caller gives up.
func sleepCtx(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return fmt.Errorf("tool: wait canceled: %w", ctx.Err())
	case <-timer.C:
		return nil
	}
}
