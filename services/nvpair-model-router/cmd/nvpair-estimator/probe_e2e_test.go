// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// freePort returns a loopback port that was free a moment ago. The estimator binds
// it immediately, so the race is confined to the gap between the probe and the
// bind.
func freePort(t *testing.T) int {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("probe port: %v", err)
	}
	defer listener.Close()
	return listener.Addr().(*net.TCPAddr).Port
}

// estimatorBinary builds the command once per test.
func estimatorBinary(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	binary := filepath.Join(dir, "nvpair-estimator")
	if os.PathSeparator == '\\' {
		binary += ".exe"
	}
	build := exec.Command("go", "build", "-o", binary, ".")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("build estimator: %v", err)
	}
	return binary
}

func fakeJSON(t *testing.T, body any) *httptest.Server {
	t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal fake reply: %v", err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(encoded)
	}))
	t.Cleanup(server.Close)
	return server
}

// TestEstimator_ProbeRecordsALocalMeasurement drives the real binary: the probe
// has to read /api/ps, select a loaded model, measure it with /api/generate, and
// publish the result through /status.
func TestEstimator_ProbeRecordsALocalMeasurement(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/ps":
			_, _ = io.WriteString(w, `{"models":[{"name":"qwen-test"}]}`)
		case "/api/generate":
			_, _ = io.WriteString(w, `{"done":true,"eval_count":16,"eval_duration":400000000}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer engine.Close()

	quality := fakeJSON(t, map[string]any{"models": []string{}, "scores": [][]float64{}})
	prefill := fakeJSON(t, map[string]any{"Nanoseconds": 7_000_000})
	waiting := fakeJSON(t, map[string]any{
		"HostUUID": "", "Engine": "", "K": 1,
		"Running": []any{}, "Queued": []any{}, "Predictions": []any{},
	})

	port := freePort(t)
	address := fmt.Sprintf("127.0.0.1:%d", port)
	command := exec.Command(estimatorBinary(t))
	command.Env = append(os.Environ(),
		"NVPAIR_ESTIMATES_URL=http://"+address,
		"NVPAIR_QUALITY_URL="+quality.URL,
		"NVPAIR_PREFILL_URL="+prefill.URL+"/estimate",
		"NVPAIR_WAITING_URL="+waiting.URL,
		"NVPAIR_NODE_ID=host-a",
		"NVPAIR_LOCAL_ENGINES={\"ollama\":\""+engine.URL+"\"}",
		"NVPAIR_TPOT_PROBE_SECONDS=1",
	)
	stdin, err := command.StdinPipe()
	if err != nil {
		t.Fatalf("stdin: %v", err)
	}
	var stderr strings.Builder
	command.Stderr = &stderr
	if err := command.Start(); err != nil {
		t.Fatalf("start estimator: %v", err)
	}
	defer func() {
		_ = stdin.Close()
		_ = command.Process.Kill()
		_ = command.Wait()
	}()

	// A finished workload is the evidence that this host recently carried a
	// request; it must not count as active work, or the probe would never run.
	upsert := func(state string) {
		payload := fmt.Sprintf(
			`{"jsonrpc":"2.0","method":"workloads:upsert","params":{"workloadInfo":{`+
				`"id":"w-1","engine":"ollama","runId":"run-1","originatedFrom":"proxy-a",`+
				`"scheduledOn":"host-a","state":%q,"createdAt":%d}}}`+"\n",
			state, time.Now().UnixMilli())
		if _, err := io.WriteString(stdin, payload); err != nil {
			t.Fatalf("write notification: %v", err)
		}
	}
	waitForStatus := func() map[string]any {
		deadline := time.Now().Add(15 * time.Second)
		for time.Now().Before(deadline) {
			response, err := http.Get("http://" + address + "/status")
			if err == nil {
				var status map[string]any
				decodeErr := json.NewDecoder(response.Body).Decode(&status)
				response.Body.Close()
				if decodeErr == nil {
					return status
				}
			}
			time.Sleep(200 * time.Millisecond)
		}
		t.Fatalf("estimator did not answer /status; stderr:\\n%s", stderr.String())
		return nil
	}

	upsert("running")
	upsert("completed")

	deadline := time.Now().Add(15 * time.Second)
	for {
		status := waitForStatus()
		if tpot, ok := status["tpot"].(map[string]any); ok {
			entry, found := tpot["host-a/ollama/qwen-test"].(map[string]any)
			if found && entry["source"] == "probe" {
				value, _ := entry["valueMs"].(float64)
				if value <= 0 {
					t.Fatalf("probe value = %v, want a positive rate", entry["valueMs"])
				}
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("no probe sample in /status: %v; stderr:\\n%s", status["tpot"], stderr.String())
		}
		time.Sleep(250 * time.Millisecond)
	}
}
