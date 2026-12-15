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

// fakeEngine serves /api/ps and /api/generate the way Ollama does.
func fakeEngine(t *testing.T, models []string, evalCount int, evalNanos int64) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/ps":
			payload := map[string]any{"models": []map[string]string{}}
			entries := make([]map[string]string, 0, len(models))
			for _, name := range models {
				entries = append(entries, map[string]string{"name": name})
			}
			payload["models"] = entries
			_ = json.NewEncoder(w).Encode(payload)
		case "/api/generate":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"eval_count":    evalCount,
				"eval_duration": evalNanos,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func probeConfig(base string) Config {
	return Config{
		TpotObservationTTL: time.Minute,
		TpotProbeTTL:       time.Minute,
		TpotMax:            time.Second,
		TpotProbeInterval:  30 * time.Second,
		TpotProbeTokens:    16,
		TpotProbeTimeout:   2 * time.Second,
		LocalHostUUID:      "host-a",
		LocalEngines:       map[string]string{"ollama": base},
	}
}

func newTestProber(t *testing.T, config Config) (*engineProber, *state, *tpotStore) {
	t.Helper()
	st := newState()
	store := newTpotStore(config)
	return newEngineProber(config, st, store), st, store
}

func TestProber_RecordsAMeasuredRateForALoadedModel(t *testing.T) {
	engine := fakeEngine(t, []string{"qwen3.6:35b"}, 16, 400_000_000)
	prober, st, store := newTestProber(t, probeConfig(engine.URL))
	st.noteActivity("host-a", time.Now())

	prober.sweep(context.Background())

	got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"),
		hostIdle: true, now: time.Now()})
	if got.source != tpotSourceProbe || got.value != 25*time.Millisecond {
		t.Fatalf("lookup = %+v, want a 25ms probe sample", got)
	}
}

func TestProber_SkipsAModelTheEngineHasNotLoaded(t *testing.T) {
	engine := fakeEngine(t, []string{}, 16, 400_000_000)
	prober, st, store := newTestProber(t, probeConfig(engine.URL))
	st.noteActivity("host-a", time.Now())

	prober.sweep(context.Background())

	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"),
		hostIdle: true, now: time.Now()}); got.source == tpotSourceProbe {
		t.Fatalf("lookup = %+v, want no probe sample for an unloaded model", got)
	}
}

func TestProber_DoesNotProbeABusyHost(t *testing.T) {
	engine := fakeEngine(t, []string{"qwen3.6:35b"}, 16, 400_000_000)
	prober, st, store := newTestProber(t, probeConfig(engine.URL))
	st.noteActivity("host-a", time.Now())
	st.applyNodes([]availableNode{{HostUUID: "host-a"}}, time.Now())
	busy := runningWorkload("w-1")
	busy.ScheduledOn = "host-a"
	st.upsertWorkload(busy, time.Now())

	prober.sweep(context.Background())

	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"),
		hostIdle: true, now: time.Now()}); got.source == tpotSourceProbe {
		t.Fatalf("lookup = %+v, want no probe while the host has work", got)
	}
}

func TestProber_DoesNotProbeAnIdleCluster(t *testing.T) {
	engine := fakeEngine(t, []string{"qwen3.6:35b"}, 16, 400_000_000)
	prober, st, store := newTestProber(t, probeConfig(engine.URL))
	// The host last carried a request well outside the active window.
	st.noteActivity("host-a", time.Now().Add(-time.Hour))

	prober.sweep(context.Background())

	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"),
		hostIdle: true, now: time.Now()}); got.source == tpotSourceProbe {
		t.Fatalf("lookup = %+v, want no probe outside the active window", got)
	}
}

func TestProber_RespectsTheProbeInterval(t *testing.T) {
	engine := fakeEngine(t, []string{"qwen3.6:35b"}, 16, 400_000_000)
	prober, st, store := newTestProber(t, probeConfig(engine.URL))
	st.noteActivity("host-a", time.Now())
	now := time.Now()
	prober.now = func() time.Time { return now }

	prober.sweep(context.Background())
	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3.6:35b"),
		hostIdle: true, now: now}); got.source != tpotSourceProbe {
		t.Fatal("the first sweep did not probe")
	}
	first := store.probe[sampleKey("host-a", "ollama", "qwen3.6:35b")].samples

	prober.sweep(context.Background())

	if got := store.probe[sampleKey("host-a", "ollama", "qwen3.6:35b")].samples; got != first {
		t.Fatalf("samples = %d, want the interval to hold the second sweep back", got)
	}
}

func TestProber_DisabledWithoutAnIdentityOrEngine(t *testing.T) {
	config := probeConfig("http://127.0.0.1:1")
	config.LocalHostUUID = ""
	if prober, _, _ := newTestProber(t, config); prober.enabled() {
		t.Fatal("probing enabled without a node id")
	}
	config = probeConfig("http://127.0.0.1:1")
	config.TpotProbeInterval = 0
	if prober, _, _ := newTestProber(t, config); prober.enabled() {
		t.Fatal("probing enabled with a zero interval")
	}
}
