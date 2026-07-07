// task.go is the framework layer of the tool package. It defines the Task
// wire type and the generic entry points (ParseTasks, Validate, Run) that
// dispatch over the registry. These functions contain no per-task logic, so
// adding a task never touches this file — see registry.go.
package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
)

// Task is one item of a plan: a Func name plus its opts as raw JSON. The opts
// bytes are decoded by the matching handler in registry.go, so Task itself
// stays generic over all task types. A plan is a JSON array of Task (see
// task.example.json).
type Task struct {
	Func string          `json:"func"`
	Opts json.RawMessage `json:"opts"`
}

// ParseTasks decodes a plan (JSON array of Task) from r. It does not validate
// the tasks — call Validate (or run with --validate) to check func names and
// opts without executing.
func ParseTasks(r io.Reader) ([]Task, error) {
	var tasks []Task
	dec := json.NewDecoder(r)
	if err := dec.Decode(&tasks); err != nil {
		return nil, fmt.Errorf("parse plan: %w", err)
	}
	return tasks, nil
}

// Validate checks that task's Func is registered and its opts decode and pass
// the per-task required-field checks — without side effects. It is the
// --validate path and the pre-flight contract for Run.
func Validate(task Task) error {
	e, ok := registry[task.Func]
	if !ok {
		return fmt.Errorf("unknown func %q", task.Func)
	}
	if err := e.validate(task.Opts); err != nil {
		return fmt.Errorf("func %q: %w", task.Func, err)
	}
	return nil
}

// Run dispatches task to its registered handler, which decodes opts and
// performs the action against the browser/holo session. It is the execute
// path. An unknown Func is an error, not a silent skip.
func (t *Tool) Run(ctx context.Context, task Task) error {
	e, ok := registry[task.Func]
	if !ok {
		return fmt.Errorf("unknown func %q", task.Func)
	}
	return e.run(ctx, t, task.Opts)
}
