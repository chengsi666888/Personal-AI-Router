// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// tpotServer builds the smallest server that can answer /tpot: the endpoint only
// needs the store.
func tpotServer(t *testing.T) (*Server, *tpotStore) {
	t.Helper()
	store := newTpotStore(Config{
		TpotObservationTTL: time.Minute,
		TpotProbeTTL:       time.Minute,
		TpotMax:            time.Second,
		TpotStatePath:      "",
	})
	service := &Service{decode: &decodeEstimator{store: store}}
	return &Server{config: Config{}, service: service, state: newState(),
		quality: newQualityClient("http://127.0.0.1:1")}, store
}

func postSample(t *testing.T, handler http.Handler, sample tpotSample) int {
	t.Helper()
	payload, err := json.Marshal(sample)
	if err != nil {
		t.Fatalf("marshal sample: %v", err)
	}
	request := httptest.NewRequest(http.MethodPost, tpotPath, bytes.NewReader(payload))
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, request)
	return recorder.Code
}

func TestTpotEndpoint_RecordsAUsableSample(t *testing.T) {
	server, store := tpotServer(t)
	now := time.Now()

	code := postSample(t, server.Handler(), tpotSample{
		Host:              "host-a",
		Engine:            "ollama",
		Model:             "qwen3.6:35b",
		GeneratedTokens:   16,
		DecodeNanos:       400_000_000,
		CreatedAtMillis:   now.Add(-2 * time.Second).UnixMilli(),
		CompletedAtMillis: now.UnixMilli(),
	})

	if code != http.StatusNoContent {
		t.Fatalf("status = %d, want 204", code)
	}
	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"), now: now}); got.value != 25*time.Millisecond {
		t.Fatalf("stored tpot = %v, want 25ms from 16 tokens over 400ms", got.value)
	}
}

func TestTpotEndpoint_AcknowledgesARejectedSampleWithoutStoringIt(t *testing.T) {
	server, store := tpotServer(t)
	now := time.Now()

	// One token reports a duration that says nothing about the rate.
	code := postSample(t, server.Handler(), tpotSample{
		Host:              "host-a",
		Engine:            "ollama",
		Model:             "qwen3.6:35b",
		GeneratedTokens:   1,
		DecodeNanos:       1000,
		CreatedAtMillis:   now.Add(-time.Second).UnixMilli(),
		CompletedAtMillis: now.UnixMilli(),
	})

	if code != http.StatusNoContent {
		t.Fatalf("status = %d, want 204 so the reporter does not retry", code)
	}
	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"), now: now}); got.value != 0 {
		t.Fatalf("stored tpot = %v, want nothing", got.value)
	}
}

func TestTpotEndpoint_RequiresIdentity(t *testing.T) {
	server, _ := tpotServer(t)

	if code := postSample(t, server.Handler(), tpotSample{GeneratedTokens: 16, DecodeNanos: 400_000_000}); code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400 for a sample without a host", code)
	}
}

func TestTpotEndpoint_BoundsTheBody(t *testing.T) {
	server, _ := tpotServer(t)
	oversized := bytes.Repeat([]byte("x"), maxTpotSample+1)
	request := httptest.NewRequest(http.MethodPost, tpotPath, bytes.NewReader(oversized))
	recorder := httptest.NewRecorder()

	server.Handler().ServeHTTP(recorder, request)

	if recorder.Code != http.StatusBadRequest && recorder.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("status = %d, want the body rejected", recorder.Code)
	}
}

func TestServer_ScoringPostStillReachesTheScoringEndpoint(t *testing.T) {
	// A scoring request is not a sample. It must reach the scoring handler, which
	// with no quality service fails the way scoring always does rather than being
	// acknowledged as a stored measurement.
	server, err := NewServer(Config{
		ListenAddress: "127.0.0.1:8261",
		QualityURL:    "http://127.0.0.1:1",
		Lambda:        0.1,
		Decode:        2 * time.Second,
		DefaultSlots:  1,
	}, nil)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	payload := []byte(`{"engine":"ollama","model":"m","path":"/api/chat","request":{"prompt":"hi"},"hosts":["host-a"]}`)
	request := httptest.NewRequest(http.MethodPost, "/", bytes.NewReader(payload))
	recorder := httptest.NewRecorder()

	server.Handler().ServeHTTP(recorder, request)

	if recorder.Code == http.StatusNoContent {
		t.Fatal("a scoring request was answered as a sample")
	}
}
func TestServer_StatusReportsMeasuredLevels(t *testing.T) {
	_, store := tpotServer(t)
	now := time.Now()
	store.record(sampleKey("host-a", "ollama", "qwen3.6:35b"), 22*time.Millisecond, tpotSourceObservation, 2, now)

	status := store.statusAll(now)

	entry, ok := status["host-a/ollama/qwen3.6:35b"]
	if !ok {
		t.Fatalf("status = %+v, want the measured level listed", status)
	}
	if entry.Source != tpotSourceObservation || entry.ValueMs < 21 || entry.ValueMs > 23 {
		t.Fatalf("entry = %+v, want the observation and its value", entry)
	}
}
