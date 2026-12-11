// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"strings"
	"time"
)

// maxTimingLine bounds one streamed line. Ollama's final object carries the whole
// prompt in a "context" array, which reaches tens of kilobytes on a long prompt,
// so a tail-only window would miss the counters. Past this size the line is not
// a response this proxy can account for, and scanning stops without affecting
// the bytes the client receives.
const maxTimingLine = 256 << 10

// engineTiming is the decode accounting an engine reports in its final frame.
type engineTiming struct {
	GeneratedTokens int
	DecodeNanos     int64
}

// tpot is the per-token decode time, zero when the frame said nothing useful.
func (t engineTiming) tpot() time.Duration {
	if t.GeneratedTokens <= 0 || t.DecodeNanos <= 0 {
		return 0
	}
	return time.Duration(t.DecodeNanos / int64(t.GeneratedTokens))
}

// timingScanner extracts engineTiming from a response body as it streams past.
//
// It is fed the same bytes the client receives and never holds them back: a
// buffered read of the body would delay the first byte and break the proxy's
// commit path, so the scanner only keeps the current partial line.
type timingScanner struct {
	partial  []byte
	overflow bool
	timing   engineTiming
	found    bool
}

func newTimingScanner() *timingScanner { return &timingScanner{} }

// feed consumes one chunk. Chunks need not align with lines.
func (s *timingScanner) feed(chunk []byte) {
	if s.found || s.overflow {
		return
	}
	for len(chunk) > 0 {
		if newline := bytes.IndexByte(chunk, '\n'); newline >= 0 {
			if len(s.partial)+newline > maxTimingLine {
				// The line crossed the limit before this chunk finished it. The
				// client still gets every byte; only accounting stops.
				s.overflow = true
				s.partial = nil
				return
			}
			s.partial = append(s.partial, chunk[:newline]...)
			s.consider(s.partial)
			s.partial = s.partial[:0]
			chunk = chunk[newline+1:]
			continue
		}
		s.partial = append(s.partial, chunk...)
		if len(s.partial) > maxTimingLine {
			s.overflow = true
			s.partial = nil
		}
		return
	}
}

// finish examines a trailing line that had no newline, which is how a
// non-streaming JSON body arrives.
func (s *timingScanner) finish() {
	if s.found || s.overflow || len(s.partial) == 0 {
		return
	}
	s.consider(s.partial)
	s.partial = nil
}

// consider reads one line, ignoring anything that is not the final frame.
func (s *timingScanner) consider(line []byte) {
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return
	}
	var frame struct {
		Done         bool  `json:"done"`
		EvalCount    int   `json:"eval_count"`
		EvalDuration int64 `json:"eval_duration"`
	}
	if err := json.Unmarshal(trimmed, &frame); err != nil {
		return
	}
	if !frame.Done || frame.EvalCount <= 0 || frame.EvalDuration <= 0 {
		return
	}
	s.timing = engineTiming{GeneratedTokens: frame.EvalCount, DecodeNanos: frame.EvalDuration}
	s.found = true
}

// timingTee passes the body through unchanged while feeding a scanner.
type timingTee struct {
	body    io.ReadCloser
	scanner *timingScanner
	done    func(engineTiming)
}

// newTimingTee wraps body so the caller can report what the engine counted. A
// response that arrived encoded cannot be scanned without decompressing it here,
// which would put a second decoder on the client's path, so those pass through
// untouched and report nothing.
func newTimingTee(body io.ReadCloser, contentEncoding string, done func(engineTiming)) io.ReadCloser {
	if body == nil || !plainEncoding(contentEncoding) {
		return body
	}
	return &timingTee{body: body, scanner: newTimingScanner(), done: done}
}

func plainEncoding(contentEncoding string) bool {
	encoding := strings.TrimSpace(strings.ToLower(contentEncoding))
	return encoding == "" || encoding == "identity"
}

func (t *timingTee) Read(p []byte) (int, error) {
	n, err := t.body.Read(p)
	if n > 0 && t.scanner != nil {
		t.scanner.feed(p[:n])
	}
	if err != nil {
		t.report()
	}
	return n, err
}

func (t *timingTee) report() {
	if t.scanner == nil || t.done == nil {
		return
	}
	t.scanner.finish()
	if t.scanner.found {
		t.done(t.scanner.timing)
	}
	t.done = nil
}

func (t *timingTee) Close() error {
	t.report()
	return t.body.Close()
}

// engineTimingReport turns one response's counters into a measured rate.
//
// It logs what the engine said and, when an estimator is configured, queues the
// same numbers for it. Reporting is best effort: the caller's request has already
// been answered by the time this runs.
func engineTimingReport(engine, model, requestID, host string, started time.Time, sender *tpotSender) func(engineTiming) {
	return func(timing engineTiming) {
		tpot := timing.tpot()
		if tpot <= 0 {
			return
		}
		slog.Debug("engine decode timing",
			"id", requestID,
			"host", host,
			"engine", engine,
			"model", model,
			"tokens", timing.GeneratedTokens,
			"decode_ms", float64(timing.DecodeNanos)/float64(time.Millisecond),
			"tpot_ms", float64(tpot)/float64(time.Millisecond))
		if sender == nil {
			return
		}
		completed := time.Now()
		sender.report(tpotReport{
			Host:              host,
			Engine:            engine,
			Model:             model,
			GeneratedTokens:   timing.GeneratedTokens,
			DecodeNanos:       timing.DecodeNanos,
			CreatedAtMillis:   started.UnixMilli(),
			CompletedAtMillis: completed.UnixMilli(),
		})
	}
}
