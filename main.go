// Command auto_fill is a vision-LLM driven web form auto-filler. It reads a
// plan (JSON array of tasks) from stdin and executes each task by driving a
// browser via a Holo vision model. The business layer that produces the plan
// is a separate program, not in this repo — so this binary contains no
// target-site URL, credential, or step data (those live in the plan, emitted
// by the private business layer).
package main

import (
	"context"
	"os"

	"auto_fill/internal/browser"
	"auto_fill/internal/cli"
	"auto_fill/internal/holo"
	"auto_fill/internal/logger"
	"auto_fill/internal/tool"
	"auto_fill/internal/version"
)

func main() {
	rc := cli.Parse()

	if err := logger.Init(); err != nil {
		panic("failed to init log: " + err.Error())
	}
	defer logger.Close()
	logger.Info("auto_fill %s started", version.Version)

	// A plan must arrive on stdin. If stdin is a terminal, nobody piped one
	// in — fail fast instead of blocking on a read that will never come.
	if stat, err := os.Stdin.Stat(); err == nil && (stat.Mode()&os.ModeCharDevice) != 0 {
		logger.Error("no plan on stdin (stdin is a terminal). pipe one: gen-plan | auto_fill")
		os.Exit(2)
	}

	tasks, err := tool.ParseTasks(os.Stdin)
	if err != nil {
		logger.Error("%v", err)
		os.Exit(1)
	}
	logger.Info("plan: %d task(s)", len(tasks))

	// --validate: parse + check every task without launching Chrome or calling
	// the API. Exits non-zero on the first invalid task.
	if rc.Validate {
		for i, task := range tasks {
			if err := tool.Validate(task); err != nil {
				logger.Error("validate task %d (%s): %v", i+1, task.Func, err)
				os.Exit(1)
			}
		}
		logger.Info("validate: %d task(s) ok", len(tasks))
		return
	}

	// Execute. The browser is launched only after the plan parses, so a bad
	// plan fails fast without opening Chrome.
	b, err := browser.NewBrowser(
		browser.WithHeadless(rc.Headless),
		browser.WithWindowSize(rc.WinW, rc.WinH),
	)
	if err != nil {
		logger.Error("launch browser: %v", err)
		os.Exit(1)
	}
	defer b.Close()

	h := holo.New(rc.APIKey, rc.ModelURL, rc.ModelName)
	t := tool.New(h, b)

	ctx := context.Background()
	for i, task := range tasks {
		logger.Info("[run] %d/%d %s", i+1, len(tasks), task.Func)
		if err := t.Run(ctx, task); err != nil {
			logger.Error("task %d (%s): %v", i+1, task.Func, err)
			os.Exit(1)
		}
	}
	logger.Info("auto_fill completed")
}
