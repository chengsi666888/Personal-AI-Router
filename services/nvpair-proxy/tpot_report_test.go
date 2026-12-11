// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestTpotURL_ReplacesTheScoringPath(t *testing.T) {
	target, err := tpotURL("http://127.0.0.1:8261/estimate")
	if err != nil {
		t.Fatalf("tpotURL: %v", err)
	}
	if target != "http://127.0.0.1:8261/tpot" {
		t.Fatalf("target = %q, want the /tpot path on the same address", target)
	}
}

func TestTpotURL_RejectsANonHTTPAddress(t *testing.T) {
	if _, err := tpotURL("127.0.0.1:8261"); err == nil {
		t.Fatal("accepted an address without a scheme")
	}
}

func TestTpotSender_PostsTheMeasuredNumbers(t *testing.T) {
	received := make(chan tpotReport, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var sample tpotReport
		if err := json.NewDecoder(r.Body).Decode(&sample); err != nil {
			t.Errorf("decode sample: %v", err)
		}
		received <- sample
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()

	sender := newTpotSender(server.URL)
	sender.send(tpotReport{
		Host:            "host-a",
		Engine:          "ollama",
		Model:           "qwen3.6:35b",
		GeneratedTokens: 16,
		DecodeNanos:     400_000_000,
	})

	sample := <-received
	if sample.Host != "host-a" || sample.Engine != "ollama" || sample.GeneratedTokens != 16 || sample.DecodeNanos != 400_000_000 {
		t.Fatalf("sample = %+v, want the measured numbers", sample)
	}
}

func TestTpotSender_IgnoresReportsWithoutAnEndpoint(t *testing.T) {
	// A proxy started without an estimator must not accumulate work or panic.
	sender := newTpotSender("")
	sender.report(tpotReport{Host: "host-a"})
	if got := len(sender.queue); got != 0 {
		t.Fatalf("queued %d samples without an endpoint", got)
	}
}

func TestTpotSender_ReportSurvivesAFullQueue(t *testing.T) {
	// Reporting is an optimisation: when the queue cannot take the sample the
	// request must still return. Fill the queue first, then report once more.
	sender := newTpotSender("http://127.0.0.1:1")
	for i := 0; i < tpotQueueSize; i++ {
		sender.queue <- tpotReport{}
	}
	sender.enqueue(tpotReport{Host: "host-a"})
	if sender.dropped.Load() == 0 {
		t.Fatal("a full queue dropped nothing, so the counter never sees back pressure")
	}
}

func TestTimingReport_ForwardsWhatTheEngineCounted(t *testing.T) {
	// The proxy reports; the estimator decides what is usable. Keeping the
	// acceptance rules in one place means they cannot drift between the two.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()
	sender := newTpotSender(server.URL)

	report := engineTimingReport("ollama", "host-a", "qwen3", "/api/generate", "req-1", timeNow(), sender)
	report(engineTiming{GeneratedTokens: 1, DecodeNanos: 1000})
	report(engineTiming{GeneratedTokens: 16, DecodeNanos: 400_000_000})

	if got := len(sender.queue); got != 2 {
		t.Fatalf("queued %d samples, want both frames forwarded for the estimator to judge", got)
	}
}

func TestTimingReport_LogsWithoutAnEstimator(t *testing.T) {
	// No estimator configured: the counters are still read, never sent.
	report := engineTimingReport("ollama", "host-a", "qwen3", "/api/generate", "req-1", timeNow(), nil)
	report(engineTiming{GeneratedTokens: 16, DecodeNanos: 400_000_000})
}

func timeNow() time.Time { return time.Now() }
func TestMeasuredResponse_OnlyAcceptsSuccessfulNativeGenerations(t *testing.T) {
	cases := []struct {
		name   string
		engine string
		path   string
		status int
		want   bool
	}{
		{"ollama chat", "ollama", "/api/chat", 200, true},
		{"ollama generate", "ollama", "/api/generate", 200, true},
		{"openai route on the same engine", "ollama", "/v1/chat/completions", 200, false},
		{"anthropic route", "ollama", "/v1/messages", 200, false},
		{"embeddings", "ollama", "/api/embed", 200, false},
		{"other engine", "llamacpp", "/api/chat", 200, false},
		{"client error", "ollama", "/api/chat", 400, false},
		{"server error", "ollama", "/api/chat", 503, false},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if got := measuredResponse(testCase.engine, testCase.path, testCase.status); got != testCase.want {
				t.Fatalf("measuredResponse(%q, %q, %d) = %v, want %v",
					testCase.engine, testCase.path, testCase.status, got, testCase.want)
			}
		})
	}
}
