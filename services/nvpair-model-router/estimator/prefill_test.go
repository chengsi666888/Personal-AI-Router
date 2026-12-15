// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// servePrefill points NVPAIR_PREFILL_URL at a stub that answers with reply.
func servePrefill(t *testing.T, reply map[string]any) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(reply)
	}))
	t.Cleanup(server.Close)
	t.Setenv("NVPAIR_PREFILL_URL", server.URL)
}

func prefillRequest() estimateRequest {
	return estimateRequest{
		Engine:  "ollama",
		RunID:   "run-1",
		ID:      "7",
		Request: json.RawMessage(`{"prompt":"hello"}`),
	}
}

func prefillDeployment() deployment {
	return deployment{host: "node-a", served: "qwen3.6:35b-a3b-q4_K_M"}
}

func TestPrefillCall_ReadsDecodeTPOT(t *testing.T) {
	// Durations must be integers: encoding/json cannot unmarshal 7e6 into a
	// time.Duration, which is why these values are written out in full.
	servePrefill(t, map[string]any{
		"Nanoseconds":           7000000,
		"DecodeTPOTNanoseconds": 25000000,
	})

	result, err := fetchPrefill(context.Background(), prefillRequest(), prefillDeployment())
	if err != nil {
		t.Fatalf("fetchPrefill: %v", err)
	}
	if result.Nanoseconds != 7*time.Millisecond {
		t.Errorf("prefill = %v, want 7ms", result.Nanoseconds)
	}
	if result.DecodeTPOT != 25*time.Millisecond {
		t.Errorf("decode tpot = %v, want 25ms", result.DecodeTPOT)
	}
}

func TestPrefillCall_WithoutDecodeTPOTLeavesZero(t *testing.T) {
	servePrefill(t, map[string]any{"Nanoseconds": 7000000})

	result, err := fetchPrefill(context.Background(), prefillRequest(), prefillDeployment())
	if err != nil {
		t.Fatalf("fetchPrefill: %v", err)
	}
	if result.DecodeTPOT != 0 {
		t.Errorf("decode tpot = %v, want 0 when the table has no decode column", result.DecodeTPOT)
	}
}

func TestPrefillCall_RejectsNonPositiveDecodeTPOT(t *testing.T) {
	servePrefill(t, map[string]any{
		"Nanoseconds":           7000000,
		"DecodeTPOTNanoseconds": -1,
	})

	result, err := fetchPrefill(context.Background(), prefillRequest(), prefillDeployment())
	if err != nil {
		t.Fatalf("fetchPrefill: %v", err)
	}
	if result.DecodeTPOT != 0 {
		t.Errorf("decode tpot = %v, want 0 for a non-positive value", result.DecodeTPOT)
	}
}

func TestPrefillCall_RejectsMissingDuration(t *testing.T) {
	servePrefill(t, map[string]any{"DecodeTPOTNanoseconds": 25000000})

	if _, err := fetchPrefill(context.Background(), prefillRequest(), prefillDeployment()); err == nil {
		t.Fatal("fetchPrefill accepted a reply without Nanoseconds")
	}
}
