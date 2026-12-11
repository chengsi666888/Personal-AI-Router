// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func testStore(t *testing.T) *tpotStore {
	t.Helper()
	store := newTpotStore(Config{
		TpotObservationTTL: 120 * time.Second,
		TpotProbeTTL:       180 * time.Second,
		TpotMax:            time.Second,
		TpotStatePath:      filepath.Join(t.TempDir(), "tpot-state.json"),
	})
	store.writeEvery = 0
	return store
}

func hostKey() tpotKey {
	return sampleKey("host-a", "ollama", "qwen3.6:35b")
}

func TestTpotStore_RejectsSamplesTooShortToMeanAnything(t *testing.T) {
	store := testStore(t)

	cases := []struct {
		name   string
		tokens int
		nanos  int64
		reason string
	}{
		{"one token reports a degenerate duration", 1, 1000, "tokens"},
		{"three tokens", 3, 300_000_000, "tokens"},
		{"decode below the floor", 16, 10_000_000, "duration"},
		{"tpot above the ceiling", 4, 8_000_000_000, "range"},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if _, reason := store.validate(testCase.tokens, testCase.nanos, time.Time{}, time.Time{}, false); reason != testCase.reason {
				t.Fatalf("reason = %q, want %q", reason, testCase.reason)
			}
		})
	}
}

func TestTpotStore_AcceptsShortButRealSamples(t *testing.T) {
	store := testStore(t)

	// Ten tokens is a valid measurement; the floor exists only to reject the
	// degenerate one- and two-token reports.
	tpot, reason := store.validate(10, 250_000_000, time.Time{}, time.Time{}, false)
	if reason != "" || tpot != 25*time.Millisecond {
		t.Fatalf("tpot=%v reason=%q, want 25ms accepted", tpot, reason)
	}
}

func TestTpotStore_RejectsASampleLongerThanTheRequest(t *testing.T) {
	store := testStore(t)
	created := time.Now()
	completed := created.Add(time.Second)

	// The engine claims 2s of decoding inside a 1s request.
	if _, reason := store.validate(16, 2_000_000_000, created, completed, true); reason != "clock" {
		t.Fatalf("reason = %q, want clock", reason)
	}
}

func TestTpotStore_ClockCheckUsesRequestStart(t *testing.T) {
	store := testStore(t)
	created := time.Now()
	// A non-streaming reply finishes the body the moment the engine is done, so
	// the interval from the first byte is nearly empty while this one is not.
	completed := created.Add(2 * time.Second)

	if _, reason := store.validate(16, 400_000_000, created, completed, true); reason != "" {
		t.Fatalf("reason = %q, want the sample accepted", reason)
	}
}

func TestTpotStore_PrefersObservationThenTableThenConfig(t *testing.T) {
	store := testStore(t)
	now := time.Now()

	if got := store.lookup(lookupRequest{key: hostKey(), observed: 12 * time.Millisecond, now: now}); got.value != 12*time.Millisecond || got.source != tpotSourceObservation {
		t.Fatalf("lookup = %+v, want the waiting observation", got)
	}
	if got := store.lookup(lookupRequest{key: hostKey(), table: 30 * time.Millisecond, now: now}); got.value != 30*time.Millisecond || got.source != tpotSourceTable {
		t.Fatalf("lookup = %+v, want the table value", got)
	}
	if got := store.lookup(lookupRequest{key: hostKey(), now: now}); got.value != 0 || got.source != tpotSourceFallback {
		t.Fatalf("lookup = %+v, want the fallback marker", got)
	}
}

func TestTpotStore_UsesReportedSamplesUntilTheyExpire(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	if ok, reason := store.record(hostKey(), 20*time.Millisecond, tpotSourceObservation, 2, now); !ok {
		t.Fatalf("record rejected: %s", reason)
	}

	if got := store.lookup(lookupRequest{key: hostKey(), now: now.Add(30 * time.Second)}); got.source != tpotSourceObservation {
		t.Fatalf("lookup = %+v, want the fresh observation", got)
	}
	if got := store.lookup(lookupRequest{key: hostKey(), table: 40 * time.Millisecond, now: now.Add(3 * time.Minute)}); got.source != tpotSourceTable {
		t.Fatalf("lookup = %+v, want the expired observation to yield to the table", got)
	}
}

func TestTpotStore_NeverUsesAnIdleProbeWhileTheHostIsBusy(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	if ok, reason := store.record(hostKey(), 14*time.Millisecond, tpotSourceProbe, 0, now); !ok {
		t.Fatalf("record rejected: %s", reason)
	}

	busy := store.lookup(lookupRequest{key: hostKey(), table: 48 * time.Millisecond, now: now})
	if busy.source != tpotSourceTable || busy.value != 48*time.Millisecond {
		t.Fatalf("busy lookup = %+v, want the table value: an idle rate would halve the estimate", busy)
	}
	idle := store.lookup(lookupRequest{key: hostKey(), hostIdle: true, now: now})
	if idle.source != tpotSourceProbe {
		t.Fatalf("idle lookup = %+v, want the probe value", idle)
	}
}

func TestTpotStore_PersistsMeasurementsOnlyAndRestoresThem(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	store.record(hostKey(), 22*time.Millisecond, tpotSourceObservation, 30, now)
	if err := store.persist(now); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})
	got := restored.lookup(lookupRequest{key: hostKey(), gpuBin: 3, now: now.Add(time.Hour)})
	if got.source != tpotSourcePersisted || got.value != 22*time.Millisecond {
		t.Fatalf("restored lookup = %+v, want the persisted 22ms", got)
	}
}

func TestTpotStore_PersistedValueYieldsWhenTheLoadBucketMoved(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	store.record(hostKey(), 14*time.Millisecond, tpotSourceProbe, 0, now)
	if err := store.persist(now); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})
	// The machine is now at 80% load; an idle measurement no longer describes it.
	got := restored.lookup(lookupRequest{key: hostKey(), gpuBin: 8, table: 48 * time.Millisecond, now: now.Add(time.Hour)})
	if got.source != tpotSourceTable {
		t.Fatalf("lookup = %+v, want the table value", got)
	}
}

func TestTpotStore_IgnoresCorruptState(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tpot-state.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatalf("write state: %v", err)
	}

	store := newTpotStore(Config{TpotStatePath: path})

	if got := store.lookup(lookupRequest{key: hostKey(), now: time.Now()}); got.source != tpotSourceFallback {
		t.Fatalf("lookup = %+v, want the fallback for an unreadable state file", got)
	}
}

func TestTpotStore_SmoothsAfterTheFirstSamples(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	key := hostKey()
	store.record(key, 20*time.Millisecond, tpotSourceObservation, 0, now)
	store.record(key, 40*time.Millisecond, tpotSourceObservation, 0, now.Add(time.Second))

	if got := store.observation[key].value; got != 30*time.Millisecond {
		t.Fatalf("value = %v, want the median of the first two samples", got)
	}
	store.record(key, 40*time.Millisecond, tpotSourceObservation, 0, now.Add(2*time.Second))
	if got := store.observation[key].value; got != 33*time.Millisecond {
		t.Fatalf("value = %v, want an exponential step from 30ms towards 40ms", got)
	}
}

func TestTpotStore_OutlierIsHeldUntilTheLevelReallyMoved(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	key := hostKey()
	store.record(key, 20*time.Millisecond, tpotSourceObservation, 0, now)

	// The third contradictory sample in a row is taken as proof that the level
	// really moved, so the first two are held back and it is adopted.
	for i := 0; i < outlierResets-1; i++ {
		if ok, reason := store.record(key, 100*time.Millisecond, tpotSourceObservation, 0, now); ok || reason != "outlier" {
			t.Fatalf("sample %d accepted=%v reason=%q, want outlier", i, ok, reason)
		}
	}
	if ok, reason := store.record(key, 100*time.Millisecond, tpotSourceObservation, 0, now); !ok {
		t.Fatalf("the sample that proves the step was rejected: %s", reason)
	}
	if got := store.observation[key].value; got != 100*time.Millisecond {
		t.Fatalf("value = %v, want the new level", got)
	}
}

func TestTpotStore_KeysAreNormalisedAcrossEnginesSpelling(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	store.record(sampleKey("host-a", "ollama", "qwen3:latest"), 20*time.Millisecond, tpotSourceObservation, 0, now)

	if got := store.lookup(lookupRequest{key: sampleKey("host-a", "ollama", "qwen3"), now: now}); got.source != tpotSourceObservation {
		t.Fatalf("lookup = %+v, want the sample stored under the engine's spelling", got)
	}
}
