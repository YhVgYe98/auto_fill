// registry.go is the extension layer of the tool package. It defines every
// task the engine can run: its Func name (the plan's "func" field), its Opts
// struct (the shape of its "opts"), and its validate/run handlers, then
// registers them in a name->entry map.
//
// Adding a new task means adding one block here (Func const + Opts struct +
// validate + run + one register line in init) plus a primitive in
// primitive.go — the framework layer in task.go stays untouched.
package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
)

// Func name constants — the set of strings allowed in a plan's "func" field.
// These are the only names Run/Validate accept; anything else is an "unknown
// func" error.
const (
	FuncOpen           = "Open"
	FuncClickButton    = "ClickButton"
	FuncInputText      = "InputText"
	FuncScrollPage     = "ScrollPage"
	FuncSelectDropdown = "SelectDropdown"
	FuncWait           = "Wait"
)

// Opts structs — the typed shape of each task's "opts" object. Field names
// mirror the JSON keys; omitempty fields are optional. These are the
// "func -> field" mapping: each task declares here exactly which opts it
// consumes.

type OpenOpts struct {
	URL string `json:"url"` // page to navigate to (becomes browser.Open)
}

type ClickButtonOpts struct {
	Desc string `json:"desc"` // natural-language element to locate and click
}

type InputTextOpts struct {
	Desc string `json:"desc"` // natural-language input field to locate
	Text string `json:"text"` // value to type (may be CJK)
}

type ScrollPageOpts struct {
	Desc string `json:"desc,omitempty"` // blank area to scroll at; "" -> default
	Dy   int    `json:"dy,omitempty"`   // per-mille of viewport height [0,1000]; 0 -> default
}

type SelectDropdownOpts struct {
	Dropdown string `json:"dropdown"`     // natural-language dropdown to open
	Item     string `json:"item"`         // text of the option to select
	Dy       int    `json:"dy,omitempty"` // per-mille scroll step [0,1000]; 0 -> default
}

type WaitOpts struct {
	Condition string `json:"condition"` // yes/no statement about the page state
}

// entry binds a Func name to its validate and run handlers. validate checks
// that opts decode and pass required-field checks without side effects (the
// --validate path). run decodes opts and performs the action (the execute
// path). Both decode the same Opts struct via decodeOpts, so the wire format
// is checked identically in both paths.
type entry struct {
	validate func(json.RawMessage) error
	run      func(ctx context.Context, t *Tool, raw json.RawMessage) error
}

// registry maps Func name -> entry. Populated by init() below.
var registry = map[string]entry{}

// register adds (or replaces) a Func's entry. Called from init().
func register(name string, v func(json.RawMessage) error, r func(context.Context, *Tool, json.RawMessage) error) {
	registry[name] = entry{validate: v, run: r}
}

// decodeOpts unmarshals raw into a typed Opts struct with
// DisallowUnknownFields, so a typo'd field name in a plan fails loudly instead
// of being silently ignored. An empty/missing opts is treated as {} (all-zero
// fields) so that required-field checks — not decode mechanics — report the
// error for a task that omitted opts entirely.
func decodeOpts[T any](raw json.RawMessage) (T, error) {
	var v T
	if len(bytes.TrimSpace(raw)) == 0 {
		return v, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return v, fmt.Errorf("decode opts: %w", err)
	}
	return v, nil
}

// dyRange checks that dy is in [0,1000] (0 means "use default" and is valid).
func dyRange(dy int) error {
	if dy < 0 || dy > 1000 {
		return fmt.Errorf("dy must be in [0,1000], got %d", dy)
	}
	return nil
}

// --- Open ---

func validateOpen(raw json.RawMessage) error {
	o, err := decodeOpts[OpenOpts](raw)
	if err != nil {
		return err
	}
	if o.URL == "" {
		return fmt.Errorf("url is required")
	}
	return nil
}

func runOpen(_ context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[OpenOpts](raw)
	if err != nil {
		return err
	}
	return t.open(o.URL)
}

// --- ClickButton ---

func validateClickButton(raw json.RawMessage) error {
	o, err := decodeOpts[ClickButtonOpts](raw)
	if err != nil {
		return err
	}
	if o.Desc == "" {
		return fmt.Errorf("desc is required")
	}
	return nil
}

func runClickButton(ctx context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[ClickButtonOpts](raw)
	if err != nil {
		return err
	}
	return t.clickButton(ctx, o.Desc)
}

// --- InputText ---

func validateInputText(raw json.RawMessage) error {
	o, err := decodeOpts[InputTextOpts](raw)
	if err != nil {
		return err
	}
	if o.Desc == "" {
		return fmt.Errorf("desc is required")
	}
	if o.Text == "" {
		return fmt.Errorf("text is required")
	}
	return nil
}

func runInputText(ctx context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[InputTextOpts](raw)
	if err != nil {
		return err
	}
	return t.inputText(ctx, o.Desc, o.Text)
}

// --- ScrollPage ---

func validateScrollPage(raw json.RawMessage) error {
	o, err := decodeOpts[ScrollPageOpts](raw)
	if err != nil {
		return err
	}
	return dyRange(o.Dy)
}

func runScrollPage(ctx context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[ScrollPageOpts](raw)
	if err != nil {
		return err
	}
	return t.scrollPage(ctx, o.Desc, o.Dy)
}

// --- SelectDropdown ---

func validateSelectDropdown(raw json.RawMessage) error {
	o, err := decodeOpts[SelectDropdownOpts](raw)
	if err != nil {
		return err
	}
	if o.Dropdown == "" {
		return fmt.Errorf("dropdown is required")
	}
	if o.Item == "" {
		return fmt.Errorf("item is required")
	}
	return dyRange(o.Dy)
}

func runSelectDropdown(ctx context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[SelectDropdownOpts](raw)
	if err != nil {
		return err
	}
	return t.selectDropdown(ctx, o.Dropdown, o.Item, o.Dy)
}

// --- Wait ---

func validateWait(raw json.RawMessage) error {
	o, err := decodeOpts[WaitOpts](raw)
	if err != nil {
		return err
	}
	if o.Condition == "" {
		return fmt.Errorf("condition is required")
	}
	return nil
}

func runWait(ctx context.Context, t *Tool, raw json.RawMessage) error {
	o, err := decodeOpts[WaitOpts](raw)
	if err != nil {
		return err
	}
	return t.wait(ctx, o.Condition)
}

// init registers every task. Adding a task = add its block above + one line
// here; task.go (framework) is never touched.
func init() {
	register(FuncOpen, validateOpen, runOpen)
	register(FuncClickButton, validateClickButton, runClickButton)
	register(FuncInputText, validateInputText, runInputText)
	register(FuncScrollPage, validateScrollPage, runScrollPage)
	register(FuncSelectDropdown, validateSelectDropdown, runSelectDropdown)
	register(FuncWait, validateWait, runWait)
}
