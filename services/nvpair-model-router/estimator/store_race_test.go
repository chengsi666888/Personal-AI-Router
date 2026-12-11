// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// The probe goroutine reads activity while the broker's workload stream writes it.
// Both must take the same lock; without it Go aborts on a concurrent map access.
func TestState_ActivityIsSafeUnderConcurrentReads(t *testing.T) {
	st := newState()
	st.applyNodes([]availableNode{{HostUUID: "host-a"}}, time.Now())

	var wait sync.WaitGroup
	for i := 0; i < 50; i++ {
		wait.Add(2)
		go func(index int) {
			defer wait.Done()
			workload := runningWorkload("w-" + string(rune('a'+index%26)))
			workload.ScheduledOn = "host-a"
			st.upsertWorkload(workload, time.Now())
		}(i)
		go func() {
			defer wait.Done()
			_ = st.lastActivityAt("host-a")
			_ = st.hostBusy("host-a")
		}()
	}
	wait.Wait()
}

// The sample endpoint writes buckets while scoring reads them.
func TestTpotStore_ReadsAndWritesAreSafeUnderConcurrency(t *testing.T) {
	store := testStore(t)
	key := hostKey()

	var wait sync.WaitGroup
	for i := 0; i < 50; i++ {
		wait.Add(2)
		go func() {
			defer wait.Done()
			store.record(key, 20*time.Millisecond, tpotSourceObservation, 2, time.Now())
		}()
		go func() {
			defer wait.Done()
			store.lookup(lookupRequest{key: key, table: 30 * time.Millisecond, now: time.Now()})
		}()
	}
	wait.Wait()
}

func TestTpotStore_FailedWriteKeepsTheStatePending(t *testing.T) {
	// A path whose parent is a file cannot be written: the state must stay dirty
	// so the next attempt retries instead of losing the measurement.
	dir := t.TempDir()
	blocker := filepath.Join(dir, "not-a-directory")
	if err := os.WriteFile(blocker, []byte("x"), 0o600); err != nil {
		t.Fatalf("write blocker: %v", err)
	}
	store := newTpotStore(Config{
		TpotObservationTTL: time.Minute,
		TpotProbeTTL:       time.Minute,
		TpotMax:            time.Second,
		TpotStatePath:      filepath.Join(blocker, "tpot-state.json"),
	})
	store.writeEvery = 0
	store.record(hostKey(), 20*time.Millisecond, tpotSourceObservation, 2, time.Now())

	if !store.dirtyForWrite(time.Now()) {
		t.Fatal("a pending write was not reported")
	}
	if err := store.persist(time.Now()); err == nil {
		t.Fatal("persist succeeded into a path that cannot exist")
	}
	if !store.dirty {
		t.Fatal("a failed write cleared the pending state")
	}
}

func TestTpotStore_UnknownLoadCannotAnswerForAKnownOne(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	// Recorded before any telemetry arrived: the load it was measured at is unknown.
	store.record(hostKey(), 14*time.Millisecond, tpotSourceObservation, -1, now)
	if err := store.persist(now); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})
	got := restored.lookup(lookupRequest{key: hostKey(), gpuBin: 0, table: 48 * time.Millisecond, now: now.Add(time.Minute)})
	if got.source != tpotSourceTable {
		t.Fatalf("lookup = %+v, want the table: an unlabelled measurement must not be trusted", got)
	}
}
