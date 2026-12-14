// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"io"
	"strings"
	"testing"
	"time"
)

// chunkedReader returns the body in the given chunk sizes, so a test can prove
// the scanner survives frames split across reads.
type chunkedReader struct {
	chunks [][]byte
	index  int
}

func (r *chunkedReader) Read(p []byte) (int, error) {
	if r.index >= len(r.chunks) {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[r.index])
	if n == len(r.chunks[r.index]) {
		r.index++
	}
	return n, nil
}

func (r *chunkedReader) Close() error { return nil }

func bodyReader(body string) io.ReadCloser {
	return io.NopCloser(strings.NewReader(body))
}

func collect(t *testing.T, body string, contentEncoding string) (engineTiming, bool) {
	t.Helper()
	var got engineTiming
	found := false
	tee := newTimingTee(bodyReader(body), contentEncoding, func(timing engineTiming) {
		got = timing
		found = true
	})
	if _, err := io.Copy(io.Discard, tee); err != nil {
		t.Fatalf("read body: %v", err)
	}
	if err := tee.Close(); err != nil {
		t.Fatalf("close body: %v", err)
	}
	return got, found
}

func TestTimingTee_OllamaStreamReportsDecodeCounters(t *testing.T) {
	stream := `{"model":"qwen3","response":"Hello"}` + "\n" +
		`{"model":"qwen3","done":true,"eval_count":16,"eval_duration":400000000}` + "\n"

	timing, found := collect(t, stream, "")

	if !found {
		t.Fatal("no timing reported for a completed Ollama stream")
	}
	if timing.GeneratedTokens != 16 || timing.DecodeNanos != 400_000_000 {
		t.Fatalf("timing = %+v, want 16 tokens over 400ms", timing)
	}
	if got := timing.tpot(); got != 25*time.Millisecond {
		t.Fatalf("tpot = %v, want 25ms", got)
	}
}

func TestTimingTee_ScansFramesSplitAcrossReads(t *testing.T) {
	stream := `{"done":true,"eval_count":8,"eval_duration":80000000}` + "\n"
	chunks := [][]byte{[]byte(stream[:10]), []byte(stream[10:25]), []byte(stream[25:])}

	var got engineTiming
	found := false
	tee := newTimingTee(&chunkedReader{chunks: chunks}, "", func(timing engineTiming) {
		got = timing
		found = true
	})
	if _, err := io.Copy(io.Discard, tee); err != nil {
		t.Fatalf("read body: %v", err)
	}
	if err := tee.Close(); err != nil {
		t.Fatalf("close body: %v", err)
	}

	if !found || got.GeneratedTokens != 8 {
		t.Fatalf("found=%v timing=%+v, want the counters from a split frame", found, got)
	}
}

func TestTimingTee_IgnoresFramesWithoutDone(t *testing.T) {
	if _, found := collect(t, `{"eval_count":16,"eval_duration":400000000}`+"\n", ""); found {
		t.Fatal("reported timing for a frame that never finished")
	}
}

func TestTimingTee_IgnoresNonJSONLines(t *testing.T) {
	if _, found := collect(t, "event: ping\n\ndata: keep-alive\n", ""); found {
		t.Fatal("reported timing for a body with no counters")
	}
}

func TestTimingTee_SkipsEncodedResponses(t *testing.T) {
	stream := `{"done":true,"eval_count":16,"eval_duration":400000000}` + "\n"

	if _, found := collect(t, stream, "gzip"); found {
		t.Fatal("scanned a gzip body without decompressing it")
	}
}

func TestTimingTee_FindsCountersAfterHugeContextField(t *testing.T) {
	// Ollama puts the whole prompt in "context" before the counters. A long
	// prompt therefore produces a final frame far larger than any tail window,
	// which is why the scanner buffers the whole line.
	context := strings.TrimSuffix(strings.Repeat("1000,", 40000), ",")
	stream := `{"done":true,"context":[` + context + `],"eval_count":32,"eval_duration":800000000}` + "\n"

	timing, found := collect(t, stream, "")

	if !found || timing.GeneratedTokens != 32 {
		t.Fatalf("found=%v timing=%+v, want the counters after a large context", found, timing)
	}
}

func TestTimingTee_StopsAtTheLineLimit(t *testing.T) {
	// A line past the limit is not a response this proxy can account for. It must
	// stop scanning without withholding the bytes.
	huge := `{"done":true,"context":["` + strings.Repeat("x", maxTimingLine+1024) + `"],"eval_count":16,"eval_duration":400000000}` + "\n"
	tee := newTimingTee(bodyReader(huge), "", func(engineTiming) {
		t.Error("reported timing for a line past the limit")
	})

	written, err := io.Copy(io.Discard, tee)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	if written != int64(len(huge)) {
		t.Fatalf("client would receive %d of %d bytes", written, len(huge))
	}
	_ = tee.Close()
}

func TestTimingTee_ReportsNonStreamingBody(t *testing.T) {
	// A non-streaming reply is one JSON object with no trailing newline.
	if _, found := collect(t, `{"done":true,"eval_count":10,"eval_duration":250000000}`, ""); !found {
		t.Fatal("no timing reported for a non-streaming body")
	}
}

func TestTimingTee_ReportsOnce(t *testing.T) {
	reports := 0
	tee := newTimingTee(bodyReader(`{"done":true,"eval_count":10,"eval_duration":250000000}`+"\n"), "", func(engineTiming) {
		reports++
	})
	_, _ = io.Copy(io.Discard, tee)
	_ = tee.Close()

	if reports != 1 {
		t.Fatalf("reported %d times, want once per response", reports)
	}
}
func TestTimingTee_ReportsWhenTheClientStopsAfterTheFinalFrame(t *testing.T) {
	// The final frame may arrive without a trailing newline when a client closes
	// early. Closing the body must still report the counters exactly once.
	body := `{"model":"qwen3","done":true,"eval_count":12,"eval_duration":240000000}`
	reports := 0
	tee := newTimingTee(bodyReader(body), "", func(engineTiming) { reports++ })

	if _, err := io.Copy(io.Discard, tee); err != nil {
		t.Fatalf("read body: %v", err)
	}
	if err := tee.Close(); err != nil {
		t.Fatalf("close body: %v", err)
	}

	if reports != 1 {
		t.Fatalf("reported %d times, want once for a body closed after its final frame", reports)
	}
}

func TestTimingTee_DoesNotReportTwiceAfterAReadError(t *testing.T) {
	reports := 0
	tee := newTimingTee(&failingReader{
		first:   []byte(`{"done":true,"eval_count":12,"eval_duration":240000000}` + "\n"),
		failure: io.ErrUnexpectedEOF,
	}, "", func(engineTiming) { reports++ })

	_, _ = io.Copy(io.Discard, tee)
	_ = tee.Close()

	if reports != 1 {
		t.Fatalf("reported %d times, want a single report", reports)
	}
}

func TestTimingTee_PassesEveryByteThrough(t *testing.T) {
	stream := `{"response":"a"}` + "\n" + `{"response":"bb"}` + "\n" + `{"done":true,"eval_count":8,"eval_duration":160000000}` + "\n"
	tee := newTimingTee(bodyReader(stream), "", func(engineTiming) {})

	var received bytes.Buffer
	if _, err := io.Copy(&received, tee); err != nil {
		t.Fatalf("read body: %v", err)
	}
	_ = tee.Close()

	if received.String() != stream {
		t.Fatalf("client received %d bytes, want all %d", received.Len(), len(stream))
	}
}

// failingReader returns one chunk and then an error.
type failingReader struct {
	first   []byte
	failure error
	sent    bool
}

func (r *failingReader) Read(p []byte) (int, error) {
	if !r.sent {
		r.sent = true
		return copy(p, r.first), nil
	}
	return 0, r.failure
}

func (r *failingReader) Close() error { return nil }

func TestTimingTee_ReportsNothingWithoutAFinalFrame(t *testing.T) {
	// A body that ends after a partial frame carries no counters, so the tee must
	// stay silent rather than invent a measurement.
	reports := 0
	tee := newTimingTee(bodyReader(`{"response":"partial"}`+"\n"), "", func(engineTiming) { reports++ })

	if _, err := io.Copy(io.Discard, tee); err != nil {
		t.Fatalf("read body: %v", err)
	}
	if err := tee.Close(); err != nil {
		t.Fatalf("close body: %v", err)
	}

	if reports != 0 {
		t.Fatalf("reported %d times without a final frame", reports)
	}
}
