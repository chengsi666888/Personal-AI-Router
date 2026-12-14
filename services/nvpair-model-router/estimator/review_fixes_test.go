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

// A host that discovery knows but telemetry has not described must not be stored
// as an idle measurement: the reader relies on the unlabelled marker.
func TestTpotEndpoint_StoresAnUnlabelledLoadAsUnknown(t *testing.T) {
	server, store := tpotServer(t)
	server.state.applyNodes([]availableNode{{HostUUID: "host-a"}}, time.Now())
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
	entry := store.observation[sampleKey("host-a", "ollama", "qwen3.6:35b")]
	if entry == nil {
		t.Fatal("the sample was not stored")
	}
	if entry.gpuPercent != -1 {
		t.Fatalf("gpuPercent = %d, want -1: no telemetry means the load is unknown", entry.gpuPercent)
	}
}

// Two buckets for one key must not produce two persisted entries: on reload the
// survivor would otherwise be whichever the map happened to yield last.
func TestTpotStore_PersistsOneEntryPerKeyAndKeepsTheObservation(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	key := hostKey()
	store.record(key, 20*time.Millisecond, tpotSourceProbe, 0, now)
	store.record(key, 24*time.Millisecond, tpotSourceObservation, 2, now)
	if err := store.persist(now); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})

	entry, ok := restored.persisted[key]
	if !ok {
		t.Fatal("the key was not restored")
	}
	if entry.Source != tpotSourceObservation || entry.TpotNanos != int64(24*time.Millisecond) {
		t.Fatalf("entry = %+v, want the observation, not the idle probe", entry)
	}
}

// /status must label the counters of the bucket that actually answered.
func TestService_TpotStatusShowsTheBucketThatAnswered(t *testing.T) {
	store := newTpotStore(Config{
		TpotObservationTTL: time.Minute,
		TpotProbeTTL:       time.Minute,
		TpotMax:            time.Second,
	})
	now := time.Now()
	key := sampleKey("host-a", "ollama", "qwen3.6:35b")
	store.record(key, 20*time.Millisecond, tpotSourceProbe, 0, now)
	for i := 0; i < 3; i++ {
		store.record(key, 20*time.Millisecond, tpotSourceObservation, 2, now)
	}
	service := &Service{decode: &decodeEstimator{store: store}, state: newState()}
	service.state.applyNodes([]availableNode{{HostUUID: "host-a"}}, now)

	status := service.tpotStatus(now)["host-a/ollama/qwen3.6:35b"]

	if status.Source != tpotSourceObservation {
		t.Fatalf("source = %q, want the observation", status.Source)
	}
	if status.Samples != 3 {
		t.Fatalf("samples = %d, want the observation's three samples", status.Samples)
	}
}

// Pointing a probe at a proxy facade would make the probe generate the workload it
// is supposed to observe.
func TestLoadConfig_RejectsAProbeOnAProxyPort(t *testing.T) {
	_, err := LoadConfig(func(name string) string {
		switch name {
		case EnvLocalEngines:
			return `{"ollama":"http://127.0.0.1:11434"}`
		case EnvFacadePorts:
			return "11434"
		}
		return ""
	})

	if err == nil {
		t.Fatal("accepted a probe target on a proxy facade port")
	}
}

// A sample body larger than the endpoint's limit is refused rather than buffered.
func TestTpotEndpoint_RefusesAnOversizedBody(t *testing.T) {
	server, _ := tpotServer(t)
	oversized := append([]byte(`{"host":"host-a","engine":"ollama","model":"m","padding":"`),
		bytes.Repeat([]byte("x"), maxTpotSample)...)
	oversized = append(oversized, []byte(`"}`)...)
	request := httptest.NewRequest(http.MethodPost, tpotPath, bytes.NewReader(oversized))
	recorder := httptest.NewRecorder()

	server.Handler().ServeHTTP(recorder, request)

	if recorder.Code == http.StatusNoContent {
		t.Fatal("an oversized body was accepted")
	}
	_ = json.NewEncoder(recorder)
}
