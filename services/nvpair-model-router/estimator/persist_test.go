// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// Two writers reaching the same state file must not interleave their temp file and
// rename: the flush on shutdown and the periodic writer can both be in flight.
func TestTpotStore_ConcurrentPersistsLeaveAValidFile(t *testing.T) {
	store := testStore(t)
	store.record(hostKey(), 20*time.Millisecond, tpotSourceObservation, 2, time.Now())

	var wait sync.WaitGroup
	for i := 0; i < 8; i++ {
		wait.Add(1)
		go func() {
			defer wait.Done()
			_ = store.persist(time.Now())
		}()
	}
	wait.Wait()

	payload, err := os.ReadFile(store.path)
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	var state persistedState
	if err := json.Unmarshal(payload, &state); err != nil {
		t.Fatalf("state file is not valid JSON: %v", err)
	}
	if len(state.Entries) != 1 {
		t.Fatalf("entries = %d, want one", len(state.Entries))
	}
	if _, err := os.Stat(store.path + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("a temp file was left behind: %v", err)
	}
}

// The write is atomic: the final file only ever appears complete.
func TestTpotStore_PersistReplacesTheFileAtomically(t *testing.T) {
	store := testStore(t)
	store.record(hostKey(), 20*time.Millisecond, tpotSourceObservation, 2, time.Now())
	if err := os.WriteFile(store.path, []byte("{old"), 0o600); err != nil {
		t.Fatalf("seed broken state: %v", err)
	}

	if err := store.persist(time.Now()); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})
	if _, ok := restored.persisted[hostKey()]; !ok {
		t.Fatal("the rewritten state did not load")
	}
}

// A measurement older than the limit must not answer for today's machine.
func TestTpotStore_ExpiredMeasurementIsNotUsed(t *testing.T) {
	store := testStore(t)
	now := time.Now()
	store.record(hostKey(), 20*time.Millisecond, tpotSourceObservation, 2, now)
	if err := store.persist(now); err != nil {
		t.Fatalf("persist: %v", err)
	}

	restored := newTpotStore(Config{TpotStatePath: store.path})
	stale := now.Add(persistedMaxAge + time.Hour)
	got := restored.lookup(lookupRequest{key: hostKey(), gpuBin: -1, table: 30 * time.Millisecond, now: stale})

	if got.source != tpotSourceTable {
		t.Fatalf("lookup = %+v, want the table: a day-old measurement is not evidence", got)
	}
}

// A cancelled context must stop the periodic writer without writing itself.
func TestServer_PersistLoopLeavesTheWriteToShutdown(t *testing.T) {
	store := newTpotStore(Config{
		TpotObservationTTL: time.Minute,
		TpotProbeTTL:       time.Minute,
		TpotMax:            time.Second,
		TpotStatePath:      filepath.Join(t.TempDir(), "tpot-state.json"),
	})
	server := &Server{service: &Service{decode: &decodeEstimator{store: store}}}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		server.persistTpot(ctx)
		close(done)
	}()
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("the writer did not stop with its context")
	}
	if _, err := os.Stat(store.path); !os.IsNotExist(err) {
		t.Fatal("the writer wrote on cancellation instead of leaving it to shutdown")
	}
}
