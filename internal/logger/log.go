// Package logger provides a process-wide logger that writes colorized output
// to stdout and plain output to a per-session run.log file. A session
// directory (session-YYYYMMDD-HHMMSS) is created at initialization and is
// reused by other packages (e.g. browser screenshot archiving).
package logger

import (
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// ANSI color codes
const (
	colorReset  = "\033[0m"
	colorRed    = "\033[31m"
	colorYellow = "\033[33m"
	colorCyan   = "\033[36m"
	colorWhite  = "\033[37m"
)

// levelToColor maps log level to its ANSI color for CLI output.
var levelToColor = map[string]string{
	"DEBUG": colorCyan,
	"INFO":  colorWhite,
	"WARN":  colorYellow,
	"ERROR": colorRed,
}

// logger wraps a file writer and a sync.Mutex for safe concurrent writes.
type logger struct {
	mu      sync.Mutex
	file    *os.File
	session string // session dir name, e.g. "session-20260702-150405"
}

// defaultLogger is the process-wide logger initialized by Init.
var defaultLogger *logger

// Init creates the session directory under the current working directory and
// opens run.log for writing. It must be called once at startup.
func Init() error {
	now := time.Now()
	session := fmt.Sprintf("session-%s", now.Format("20060102-150405"))
	sessionDir := filepath.Join(".", session)

	if err := os.MkdirAll(sessionDir, 0o755); err != nil {
		return fmt.Errorf("create session dir: %w", err)
	}

	logPath := filepath.Join(sessionDir, "run.log")
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("open run.log: %w", err)
	}

	defaultLogger = &logger{
		file:    f,
		session: session,
	}

	// Also configure standard log to write to the file (rod uses stdlib log).
	log.SetOutput(io.MultiWriter(os.Stdout, f))
	log.SetFlags(0)

	return nil
}

// Close flushes and closes the log file.
func Close() {
	if defaultLogger != nil && defaultLogger.file != nil {
		defaultLogger.file.Close()
	}
}

// logf is the internal formatter. It formats the message, writes it to the
// file (plain) and to stdout (with ANSI colors).
func (l *logger) logf(level, format string, args ...interface{}) {
	now := time.Now()
	ts := now.Format("2006-01-02 15:04:05")
	msg := fmt.Sprintf(format, args...)

	// Plain line for file
	plain := fmt.Sprintf("[%s] [%-5s] %s\n", ts, level, msg)

	// Colorized line for stdout
	color, ok := levelToColor[level]
	if !ok {
		color = colorReset
	}
	colored := fmt.Sprintf(
		"%s[%s]%s %s[%-5s]%s %s\n",
		colorCyan, ts, colorReset,
		color, level, colorReset,
		msg,
	)

	l.mu.Lock()
	defer l.mu.Unlock()

	os.Stdout.WriteString(colored)
	if l.file != nil {
		l.file.WriteString(plain)
	}
}

// --- Log functions ---

// Debug prints a DEBUG level message.
func Debug(format string, args ...interface{}) {
	if defaultLogger == nil {
		return
	}
	defaultLogger.logf("DEBUG", format, args...)
}

// Info prints an INFO level message.
func Info(format string, args ...interface{}) {
	if defaultLogger == nil {
		return
	}
	defaultLogger.logf("INFO", format, args...)
}

// Warn prints a WARN level message.
func Warn(format string, args ...interface{}) {
	if defaultLogger == nil {
		return
	}
	defaultLogger.logf("WARN", format, args...)
}

// Error prints an ERROR level message.
func Error(format string, args ...interface{}) {
	if defaultLogger == nil {
		return
	}
	defaultLogger.logf("ERROR", format, args...)
}

// SessionDir returns the current session directory name. Returns an empty
// string if the logger has not been initialized.
func SessionDir() string {
	if defaultLogger == nil {
		return ""
	}
	return defaultLogger.session
}
