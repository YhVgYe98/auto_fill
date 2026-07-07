// Package holo provides a client for the H Company Holo vision-language
// models (https://hub.hcompany.ai). It exposes two modes, both built on the
// OpenAI-compatible Chat Completions API at https://api.hcompany.ai/v1:
//
//   - Element localization: given a PNG screenshot and a natural-language
//     target description, the model returns the click coordinates of the
//     described element. See [Client.Locate].
//   - Condition checking: given a PNG screenshot and a natural-language
//     condition, the model returns whether the condition holds in the image.
//     See [Client.Check].
//
// In element-localization mode the model is constrained (via
// structured_outputs) to emit {"x","y"} integers normalized to the submitted
// image in the range [0, 1000], with the origin at the top-left corner.
// Locate scales these back to pixel coordinates using the screenshot's own
// dimensions, so the result maps directly onto the image bytes that were
// sent — and thus onto a same-size browser viewport captured with
// device-pixel-ratio 1.
//
// In condition-checking mode the model is constrained to emit
// {"satisfied": bool}; Check returns that boolean verbatim, with no
// coordinate scaling involved.
//
// Reference: https://hub.hcompany.ai/element-localization
package holo

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"net/http"
	"strings"
	"syscall"
	"time"
)

// Retry policy for transient transport errors.
const (
	defaultTimeout = 60 * time.Second
	maxAttempts    = 3                      // total tries on transient errors
	retryBaseWait  = 800 * time.Millisecond // doubles per attempt
)

// Point is a pixel coordinate within the screenshot, origin top-left.
type Point struct {
	X int
	Y int
}

// Client calls the Holo vision API.
type Client struct {
	apiKey  string
	baseURL string // e.g. "https://api.hcompany.ai/v1" (no trailing slash)
	model   string
	http    *http.Client
}

// Option configures a Client at construction time.
type Option func(*Client)

// WithHTTPClient overrides the default *http.Client (e.g. to set a proxy or
// a different timeout).
func WithHTTPClient(c *http.Client) Option {
	return func(cl *Client) { cl.http = c }
}

// New returns a Holo client. apiKey, baseURL and model are required and
// used verbatim — this package applies no defaults, so the caller (typically
// the config layer) is the single source of truth for the endpoint and model.
func New(apiKey, baseURL, model string, opts ...Option) *Client {
	c := &Client{
		apiKey:  apiKey,
		baseURL: strings.TrimRight(baseURL, "/"),
		model:   model,
		http:    &http.Client{Timeout: defaultTimeout},
	}
	for _, o := range opts {
		o(c)
	}
	return c
}

// localizerSchema is the JSON Schema constraining the model output to
// {"x": int[0,1000], "y": int[0,1000]}. It mirrors the Pydantic
// VisualLocalizerOutput schema from the Holo element-localization guide and
// is supplied both to structured_outputs and inline in the prompt (the model
// was trained with the schema visible in both places).
var localizerSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"x": map[string]any{
			"type":        "integer",
			"minimum":     0,
			"maximum":     1000,
			"description": "X coordinate as integer in [0, 1000]",
		},
		"y": map[string]any{
			"type":        "integer",
			"minimum":     0,
			"maximum":     1000,
			"description": "Y coordinate as integer in [0, 1000]",
		},
	},
	"required": []string{"x", "y"},
}

// checkSchema is the JSON Schema constraining the model output to
// {"satisfied": bool}, used by Check. As with localizerSchema it is supplied
// both to structured_outputs and inline in the prompt.
var checkSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"satisfied": map[string]any{
			"type":        "boolean",
			"description": "Whether the described condition is met in the image",
		},
	},
	"required": []string{"satisfied"},
}

// findOrSkipSchema constrains output to {found: bool, x: int[0,1000], y: int[0,1000]}.
// It merges Check (presence) and Locate (coordinate) into one call: the model
// both decides whether the target is visible AND reports its click point.
//
// found is the primary signal — when false, the x/y fields are meaningless
// and the caller ignores them. The prompt instructs the model to emit
// found=false with x=y=0 (a well-defined behavior, so the model isn't left to
// guess what to write), but the caller does NOT validate that consistency:
// found=false means the model denies the target's presence, so the coordinates
// are noise regardless of their value. Trusting found sidesteps the unsolvable
// "found=false but coords != (0,0)" judgment problem while still giving the
// model a clear output convention.
var findOrSkipSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"found": map[string]any{
			"type":        "boolean",
			"description": "Whether the described target is present in the image",
		},
		"x": map[string]any{
			"type":        "integer",
			"minimum":     0,
			"maximum":     1000,
			"description": "X coordinate as integer in [0,1000]; meaningless when found is false",
		},
		"y": map[string]any{
			"type":        "integer",
			"minimum":     0,
			"maximum":     1000,
			"description": "Y coordinate as integer in [0,1000]; meaningless when found is false",
		},
	},
	"required": []string{"found", "x", "y"},
}

// chatRequest is the OpenAI-compatible Chat Completions request body.
// structured_outputs and chat_template_kwargs are top-level fields: in the
// Python OpenAI SDK they are passed via extra_body, which merges them into
// the root JSON object rather than nesting them.
type chatRequest struct {
	Model              string             `json:"model"`
	Messages           []chatMessage      `json:"messages"`
	Temperature        float64            `json:"temperature"`
	StructuredOutputs  structuredOutput   `json:"structured_outputs"`
	ChatTemplateKwargs chatTemplateKwargs `json:"chat_template_kwargs"`
}

type chatMessage struct {
	Role    string        `json:"role"`
	Content []contentPart `json:"content"`
}

type contentPart struct {
	Type     string        `json:"type"`
	Text     string        `json:"text,omitempty"`
	ImageURL *imageURLPart `json:"image_url,omitempty"`
}

type imageURLPart struct {
	URL string `json:"url"`
}

type structuredOutput struct {
	JSON map[string]any `json:"json"`
}

type chatTemplateKwargs struct {
	EnableThinking bool `json:"enable_thinking"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *apiError `json:"error,omitempty"`
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"`
}

// buildBody marshals a chat-completions request: a single user message
// containing the screenshot image followed by prompt text, constrained by
// the given JSON schema. The same structure serves both element
// localization (schema {x,y}) and condition checking (schema {satisfied}).
func (c *Client) buildBody(prompt string, screenshot []byte, schema map[string]any) ([]byte, error) {
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(screenshot)
	body, err := json.Marshal(chatRequest{
		Model:              c.model,
		Temperature:        0.0,
		StructuredOutputs:  structuredOutput{JSON: schema},
		ChatTemplateKwargs: chatTemplateKwargs{EnableThinking: false},
		Messages: []chatMessage{{
			Role: "user",
			Content: []contentPart{
				{Type: "image_url", ImageURL: &imageURLPart{URL: dataURL}},
				{Type: "text", Text: prompt},
			},
		}},
	})
	if err != nil {
		return nil, fmt.Errorf("holo: marshal request: %w", err)
	}
	return body, nil
}

// chat posts a marshaled chat-completions request body to the API and returns
// the trimmed text content of the first choice. It applies the package retry
// policy for transient transport errors, 429 and 5xx. The caller builds the
// request body (via buildBody) and parses the returned content into its own
// shape ({x,y} for Locate, {satisfied} for Check).
func (c *Client) chat(ctx context.Context, body []byte) (string, error) {
	url := c.baseURL + "/chat/completions"

	var (
		respBody []byte
		status   int
		lastErr  error
	)
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return "", fmt.Errorf("holo: build request: %w", err)
		}
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)

		resp, err := c.http.Do(httpReq)
		if err != nil {
			// Transient transport errors (EOF, connection reset, ...) are
			// retried; a canceled or deadline-exceeded caller context is not.
			if isTransientNetErr(err) && attempt < maxAttempts {
				lastErr = err
				backoff(ctx, attempt)
				continue
			}
			return "", fmt.Errorf("holo: http request: %w", err)
		}

		respBody, err = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil {
			if isTransientNetErr(err) && attempt < maxAttempts {
				lastErr = err
				backoff(ctx, attempt)
				continue
			}
			return "", fmt.Errorf("holo: read response: %w", err)
		}
		status = resp.StatusCode

		// Retry on rate-limit and 5xx server errors.
		if (status == http.StatusTooManyRequests || status >= 500) && attempt < maxAttempts {
			lastErr = fmt.Errorf("holo: api error (HTTP %d)", status)
			backoff(ctx, attempt)
			continue
		}
		break
	}

	if status != http.StatusOK {
		var er chatResponse
		_ = json.Unmarshal(respBody, &er)
		if er.Error != nil && er.Error.Message != "" {
			return "", fmt.Errorf("holo: api error (HTTP %d): %s", status, er.Error.Message)
		}
		snippet := string(respBody)
		if len(snippet) > 512 {
			snippet = snippet[:512] + "..."
		}
		if lastErr != nil {
			return "", fmt.Errorf("holo: api error (HTTP %d) after %d attempts: %s (last: %v)", status, maxAttempts, snippet, lastErr)
		}
		return "", fmt.Errorf("holo: api error (HTTP %d): %s", status, snippet)
	}

	var r chatResponse
	if err := json.Unmarshal(respBody, &r); err != nil {
		return "", fmt.Errorf("holo: parse response: %w", err)
	}
	if len(r.Choices) == 0 {
		return "", fmt.Errorf("holo: empty choices in response")
	}
	return strings.TrimSpace(r.Choices[0].Message.Content), nil
}

// validateCommon checks the shared preconditions for every model call:
// credentials configured, and a non-empty screenshot and prompt. noun names
// the prompt in the empty-prompt error message ("target" or "condition"),
// preserving the per-method wording callers may match on.
func (c *Client) validateCommon(screenshot []byte, prompt, noun string) error {
	if c.apiKey == "" {
		return fmt.Errorf("holo: api key is empty")
	}
	if c.baseURL == "" {
		return fmt.Errorf("holo: base url is empty (configure url in config)")
	}
	if c.model == "" {
		return fmt.Errorf("holo: model name is empty (configure model_name in config)")
	}
	if len(screenshot) == 0 {
		return fmt.Errorf("holo: screenshot is empty")
	}
	if strings.TrimSpace(prompt) == "" {
		return fmt.Errorf("holo: %s description is empty", noun)
	}
	return nil
}

// Locate sends a PNG screenshot and a target description to the Holo model
// and returns the pixel coordinate of the described element. target should be
// a natural-language location description, e.g. "the 'Sign in' button in the
// top-right corner". The returned Point is in pixel coordinates of the
// screenshot (origin top-left), ready to feed directly to a mouse move/click.
//
// The same image bytes passed here must be the ones the screenshot was
// captured at; do not resize or crop between capture and Locate, or the
// returned coordinates will not align with the viewport.
func (c *Client) Locate(ctx context.Context, screenshot []byte, target string) (Point, error) {
	if err := c.validateCommon(screenshot, target, "target"); err != nil {
		return Point{}, err
	}

	// Decode the PNG dimensions (header only — no full decode) so we can
	// scale the model's [0,1000] coordinates back to pixels.
	cfg, err := png.DecodeConfig(bytes.NewReader(screenshot))
	if err != nil {
		return Point{}, fmt.Errorf("holo: decode screenshot png: %w", err)
	}
	width, height := cfg.Width, cfg.Height
	if width <= 0 || height <= 0 {
		return Point{}, fmt.Errorf("holo: invalid screenshot dimensions %dx%d", width, height)
	}

	schemaJSON, err := json.Marshal(localizerSchema)
	if err != nil {
		return Point{}, fmt.Errorf("holo: marshal schema: %w", err)
	}

	// Prompt mirrors the official element-localization example.
	prompt := "Localize an element on the GUI image according to the provided " +
		"target and output a click position.\n" +
		" * You must output a valid JSON following the format: " + string(schemaJSON) + "\n" +
		" Your target is:\n" + target

	body, err := c.buildBody(prompt, screenshot, localizerSchema)
	if err != nil {
		return Point{}, err
	}

	content, err := c.chat(ctx, body)
	if err != nil {
		return Point{}, err
	}

	var pt struct {
		X int `json:"x"`
		Y int `json:"y"`
	}
	if err := json.Unmarshal([]byte(content), &pt); err != nil {
		return Point{}, fmt.Errorf("holo: parse model content %q: %w", content, err)
	}

	// Scale [0,1000] -> pixels, matching the screenshot bytes we sent.
	absX := int(float64(pt.X) / 1000.0 * float64(width))
	absY := int(float64(pt.Y) / 1000.0 * float64(height))
	// Clamp into bounds as a safety net.
	if absX < 0 {
		absX = 0
	} else if absX >= width {
		absX = width - 1
	}
	if absY < 0 {
		absY = 0
	} else if absY >= height {
		absY = height - 1
	}
	return Point{X: absX, Y: absY}, nil
}

// Check sends a PNG screenshot and a natural-language condition to the Holo
// model and returns whether the condition holds in the image. condition
// should be a yes/no statement about the page state, e.g. "the blue title at
// the top of the page reads '信息填报系统'". The model is constrained to emit
// {"satisfied": bool}; Check returns that boolean.
//
// Like Locate, the screenshot passed here must reflect the state to be
// judged — capture and check without intervening actions.
func (c *Client) Check(ctx context.Context, screenshot []byte, condition string) (bool, error) {
	if err := c.validateCommon(screenshot, condition, "condition"); err != nil {
		return false, err
	}

	schemaJSON, err := json.Marshal(checkSchema)
	if err != nil {
		return false, fmt.Errorf("holo: marshal schema: %w", err)
	}

	prompt := "Check whether the described condition is met in the GUI image " +
		"and output a boolean result.\n" +
		" * You must output a valid JSON following the format: " + string(schemaJSON) + "\n" +
		" Your condition is:\n" + condition

	body, err := c.buildBody(prompt, screenshot, checkSchema)
	if err != nil {
		return false, err
	}

	content, err := c.chat(ctx, body)
	if err != nil {
		return false, err
	}

	var res struct {
		Satisfied bool `json:"satisfied"`
	}
	if err := json.Unmarshal([]byte(content), &res); err != nil {
		return false, fmt.Errorf("holo: parse model content %q: %w", content, err)
	}
	return res.Satisfied, nil
}

// FindOrSkip sends a PNG screenshot and a target description to the Holo
// model and returns whether the target is visible and, if so, its pixel
// coordinate. It merges Check and Locate into a single call: the model
// decides presence and reports the click point in one structured response,
// halving the request count versus a Check-then-Locate sequence on a hit.
//
// found is the primary signal: when false, the returned Point is zero and
// MUST be ignored — see findOrSkipSchema for why the caller trusts found and
// disregards the coordinates entirely on a miss. target should be a
// natural-language description, e.g. "the option matching '建筑工程' in the
// open dropdown list".
//
// Like Locate, the screenshot passed here must be the bytes just captured;
// do not resize or crop between capture and FindOrSkip, or a hit's returned
// coordinates will not align with the viewport.
func (c *Client) FindOrSkip(ctx context.Context, screenshot []byte, target string) (bool, Point, error) {
	if err := c.validateCommon(screenshot, target, "target"); err != nil {
		return false, Point{}, err
	}

	// Decode the PNG dimensions (header only) so we can scale the model's
	// [0,1000] coordinates back to pixels — same as Locate.
	cfg, err := png.DecodeConfig(bytes.NewReader(screenshot))
	if err != nil {
		return false, Point{}, fmt.Errorf("holo: decode screenshot png: %w", err)
	}
	width, height := cfg.Width, cfg.Height
	if width <= 0 || height <= 0 {
		return false, Point{}, fmt.Errorf("holo: invalid screenshot dimensions %dx%d", width, height)
	}

	schemaJSON, err := json.Marshal(findOrSkipSchema)
	if err != nil {
		return false, Point{}, fmt.Errorf("holo: marshal schema: %w", err)
	}

	prompt := "Find an element matching the target on the GUI image.\n" +
		" * If the target IS present, set found=true and output its click position as {x,y} integers in [0,1000].\n" +
		" * If the target is NOT present, set found=false and output x=0, y=0.\n" +
		" * You must output a valid JSON following the format: " + string(schemaJSON) + "\n" +
		" Your target is:\n" + target

	body, err := c.buildBody(prompt, screenshot, findOrSkipSchema)
	if err != nil {
		return false, Point{}, err
	}

	content, err := c.chat(ctx, body)
	if err != nil {
		return false, Point{}, err
	}

	var res struct {
		Found bool `json:"found"`
		X     int  `json:"x"`
		Y     int  `json:"y"`
	}
	if err := json.Unmarshal([]byte(content), &res); err != nil {
		return false, Point{}, fmt.Errorf("holo: parse model content %q: %w", content, err)
	}

	// found is authoritative. On a miss the coordinates are noise — return a
	// zero point and let the caller ignore it. Do NOT validate res.X/Y here.
	if !res.Found {
		return false, Point{}, nil
	}

	// Scale [0,1000] -> pixels, matching the screenshot bytes we sent.
	absX := int(float64(res.X) / 1000.0 * float64(width))
	absY := int(float64(res.Y) / 1000.0 * float64(height))
	if absX < 0 {
		absX = 0
	} else if absX >= width {
		absX = width - 1
	}
	if absY < 0 {
		absY = 0
	} else if absY >= height {
		absY = height - 1
	}
	return true, Point{X: absX, Y: absY}, nil
}

// isTransientNetErr reports whether err is a transport error worth retrying
// (EOF, unexpected EOF, connection reset). Caller-context cancellation and
// deadlines are not retried — the caller's context is already done.
func isTransientNetErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	if errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE) {
		return true
	}
	s := err.Error()
	return strings.Contains(s, "connection reset") ||
		strings.Contains(s, "broken pipe") ||
		strings.Contains(s, "EOF")
}

// backoff sleeps for an exponentially growing duration, respecting ctx.
func backoff(ctx context.Context, attempt int) {
	d := retryBaseWait * time.Duration(1<<(attempt-1))
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-t.C:
	}
}
