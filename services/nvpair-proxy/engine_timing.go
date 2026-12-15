// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// maxTimingLine bounds one streamed line. Ollama's final object carries the whole
// prompt in a "context" array, which reaches tens of kilobytes on a long prompt,
// so a tail-only window would miss the counters. Past this size the line is not a
// response this proxy can account for, and scanning stops without affecting the
// bytes the client receives.
const maxTimingLine = 256 << 10

// timingQueue bounds how many chunks may wait for the parser. It is sized to hold
// a whole maximum-length line at the runtime copy buffer size, because dropping a
// chunk from the middle of a line would leave an unparsable tail. Past that, the
// sample is lost rather than the client being made to wait.
const timingQueue = 64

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
// It only keeps the current partial line. The caller feeds it copies of the bytes
// the client receives, so the body itself is never buffered.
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
			if s.found {
				return
			}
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
	if len(line) > maxTimingLine {
		// The limit is enforced here as well as while buffering: a reader may
		// hand over the whole line at once, bypassing the incremental check.
		s.overflow = true
		s.partial = nil
		return
	}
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

// timingTee passes the body through unchanged while a parser goroutine reads a
// copy of the bytes.
//
// Read only copies and hands the copy to a bounded queue, so the client's stream
// never waits for JSON parsing — the final frame of an Ollama reply can carry the
// whole prompt and would otherwise be decoded on the copy goroutine.
type timingTee struct {
	body    io.ReadCloser
	sink    chan []byte
	scanner *timingScanner
	done    func(engineTiming)
	dropped atomic.Int64

	once  sync.Once
	ready chan struct{}
}

// newTimingTee wraps body so the caller can report what the engine counted. A
// response that arrived encoded cannot be scanned without decompressing it here,
// which would put a second decoder on the client's path, so those pass through
// untouched and report nothing.
func newTimingTee(body io.ReadCloser, contentEncoding string, done func(engineTiming)) io.ReadCloser {
	if body == nil || !plainEncoding(contentEncoding) {
		return body
	}
	tee := &timingTee{
		body:    body,
		sink:    make(chan []byte, timingQueue),
		scanner: newTimingScanner(),
		done:    done,
		ready:   make(chan struct{}),
	}
	go tee.parse()
	return tee
}

func plainEncoding(contentEncoding string) bool {
	encoding := strings.TrimSpace(strings.ToLower(contentEncoding))
	return encoding == "" || encoding == "identity"
}

func (t *timingTee) Read(p []byte) (int, error) {
	n, err := t.body.Read(p)
	if n > 0 {
		// A fresh slice per chunk keeps the client's buffer reusable; the copy is
		// the price of decoding off this goroutine.
		chunk := make([]byte, n)
		copy(chunk, p[:n])
		select {
		case t.sink <- chunk:
		default:
			t.dropped.Add(1)
		}
	}
	if err != nil {
		t.finish()
	}
	return n, err
}

// parse reads queued chunks until the body ends.
func (t *timingTee) parse() {
	defer close(t.ready)
	for chunk := range t.sink {
		t.scanner.feed(chunk)
	}
	t.scanner.finish()
	if t.scanner.found && t.done != nil {
		t.done(t.scanner.timing)
	}
}

// finish stops the parser and waits briefly for it, so a caller that closes
// early still reports once without blocking the response path indefinitely.
func (t *timingTee) finish() {
	t.once.Do(func() {
		close(t.sink)
		select {
		case <-t.ready:
		case <-time.After(250 * time.Millisecond):
			// Leave the parser to finish on its own; the response is over and the
			// only thing at stake is this one sample.
			slog.Debug("engine timing parser did not finish in time")
		}
	})
}

func (t *timingTee) Close() error {
	t.finish()
	return t.body.Close()
}

// nativeGeneration reports whether this engine and path speak the dialect whose
// final frame carries eval_count/eval_duration.
//
// The OpenAI and Anthropic routes on the same engine do not, and a non-generation
// endpoint never will, so wrapping them would only buffer bytes for no evidence.
func nativeGeneration(engine, path string) bool {
	return engine == "ollama" && (path == "/api/chat" || path == "/api/generate")
}

// measuredResponse reports whether a response may be accounted for at all: only
// a successful generation describes a decode rate.
func measuredResponse(engine, path string, status int) bool {
	return status >= 200 && status < 300 && nativeGeneration(engine, path)
}

// engineTimingReport turns one response's counters into a measured rate.
//
// It logs what the engine said and, when an estimator is configured, queues the
// same numbers for it. The node id is part of the sample because the rate belongs
// to one host, not to a model in general.
func engineTimingReport(engine, host, model, path, requestID string, started time.Time, sender *tpotSender) func(engineTiming) {
	return func(timing engineTiming) {
		tpot := timing.tpot()
		if tpot <= 0 {
			return
		}
		slog.Debug("engine decode timing",
			"id", requestID,
			"node_id", host,
			"engine", engine,
			"model", model,
			"path", path,
			"tokens", timing.GeneratedTokens,
			"decode_ms", float64(timing.DecodeNanos)/float64(time.Millisecond),
			"tpot_ms", float64(tpot)/float64(time.Millisecond))
		if sender == nil {
			return
		}
		sender.report(tpotReport{
			Host:              host,
			Engine:            engine,
			Model:             model,
			GeneratedTokens:   timing.GeneratedTokens,
			DecodeNanos:       timing.DecodeNanos,
			CreatedAtMillis:   started.UnixMilli(),
			CompletedAtMillis: time.Now().UnixMilli(),
		})
	}
}
