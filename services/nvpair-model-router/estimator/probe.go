// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"
)

// probeActiveWindow is how recently a host must have carried a request before an
// idle probe is allowed. Probing outside that window would keep a model resident
// that the engine would otherwise unload.
const probeActiveWindow = 10 * time.Minute

// probeJitter spreads probes so several models on one host do not run together.
const probeJitter = 0.2

// probePrompt asks for a list long enough that a normal model produces more than
// the minimum sample length.
const probePrompt = "List sixteen common English words, one per line, with no introduction."

// engineProber measures an idle local engine's decode rate so the estimator has a
// current value without waiting for traffic.
type engineProber struct {
	config  Config
	state   *state
	store   *tpotStore
	client  *http.Client
	now     func() time.Time
	mu      sync.Mutex
	nextDue map[tpotKey]time.Time
}

func newEngineProber(config Config, st *state, store *tpotStore) *engineProber {
	return &engineProber{
		config:  config,
		state:   st,
		store:   store,
		client:  &http.Client{Timeout: config.TpotProbeTimeout},
		now:     time.Now,
		nextDue: map[tpotKey]time.Time{},
	}
}

// run probes while ctx lives. It returns immediately when probing is off.
func (p *engineProber) run(ctx context.Context) {
	if !p.enabled() {
		return
	}
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.sweep(ctx)
		}
	}
}

func (p *engineProber) enabled() bool {
	return p != nil && p.config.TpotProbeInterval > 0 && p.config.LocalHostUUID != "" &&
		len(p.config.LocalEngines) > 0
}

// sweep probes every loaded model that is due.
func (p *engineProber) sweep(ctx context.Context) {
	if !p.enabled() {
		return
	}
	now := p.now()
	host := p.config.LocalHostUUID
	if p.state.hostBusy(host) {
		return
	}
	// Only probe during a period the machine is in use: an idle-cluster probe
	// would keep weights loaded that nothing is asking for.
	last := p.state.lastActivityAt(host)
	if last.IsZero() || now.Sub(last) > probeActiveWindow {
		// Nothing has run here recently, so a probe would only keep weights
		// resident that the engine would otherwise unload.
		return
	}
	if p.recentObservation(host, now) {
		// Traffic just told us the rate; a probe would only add load.
		return
	}
	for engine, base := range p.config.LocalEngines {
		models, err := p.loadedModels(ctx, base)
		if err != nil {
			slog.Debug("probe cannot list models", "engine", engine, "error", err)
			continue
		}
		for _, model := range models {
			key := sampleKey(host, engine, model)
			if !p.due(key, now) {
				continue
			}
			p.probe(ctx, engine, base, model, key, now)
		}
	}
}

// loadedModels lists the models an engine holds in memory. Probing an unloaded
// model would make the engine read weights from disk, which is a multi-second
// operation attributed to nothing.
func (p *engineProber) loadedModels(ctx context.Context, base string) ([]string, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimSuffix(base, "/")+"/api/ps", nil)
	if err != nil {
		return nil, err
	}
	response, err := p.client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("api/ps HTTP %d", response.StatusCode)
	}
	var listing struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(response.Body).Decode(&listing); err != nil {
		return nil, err
	}
	models := make([]string, 0, len(listing.Models))
	for _, entry := range listing.Models {
		if entry.Name != "" {
			models = append(models, entry.Name)
		}
	}
	return models, nil
}

// probe measures one model and records the result when it is usable.
func (p *engineProber) probe(ctx context.Context, engine, base, model string, key tpotKey, now time.Time) {
	p.schedule(key, now)
	payload, err := json.Marshal(map[string]any{
		"model":  model,
		"prompt": probePrompt,
		"stream": false,
		"options": map[string]any{
			"num_predict": p.config.TpotProbeTokens,
			"temperature": 0,
		},
	})
	if err != nil {
		return
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimSuffix(base, "/")+"/api/generate", bytes.NewReader(payload))
	if err != nil {
		return
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := p.client.Do(request)
	if err != nil {
		slog.Debug("probe failed", "engine", engine, "model", model, "error", err)
		return
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		slog.Debug("probe rejected", "engine", engine, "model", model, "status", response.StatusCode)
		return
	}
	var result struct {
		EvalCount    int   `json:"eval_count"`
		EvalDuration int64 `json:"eval_duration"`
	}
	if err := json.NewDecoder(response.Body).Decode(&result); err != nil {
		return
	}
	completed := p.now()
	// The probe measures the engine's own counters, and its wall clock also covers
	// prefill, so the request-length check does not apply here.
	tpot, reason := p.store.validate(result.EvalCount, result.EvalDuration, time.Time{}, time.Time{}, false)
	if reason != "" {
		slog.Debug("probe sample unusable", "engine", engine, "model", model, "reason", reason)
		return
	}
	p.store.record(key, tpot, tpotSourceProbe, 0, completed)
}

// due reports whether this model's probe interval has elapsed, with jitter so
// several models on one host do not run at the same moment.
func (p *engineProber) due(key tpotKey, now time.Time) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	next, seen := p.nextDue[key]
	if seen && now.Before(next) {
		return false
	}
	return true
}

// schedule sets the next probe time for a model.
func (p *engineProber) schedule(key tpotKey, now time.Time) {
	interval := p.config.TpotProbeInterval
	// A stable offset per key spreads the schedule without a random source.
	offset := time.Duration(len(key.model)%7) * interval / 20
	spread := time.Duration(float64(interval) * probeJitter / 2)
	p.mu.Lock()
	p.nextDue[key] = now.Add(interval + offset - spread)
	p.mu.Unlock()
}

// recentObservation reports whether traffic produced a decode measurement for this
// host recently. The estimator prefers that evidence, so a probe would compete
// with it for nothing.
func (p *engineProber) recentObservation(host string, now time.Time) bool {
	p.store.mu.Lock()
	defer p.store.mu.Unlock()
	for key, entry := range p.store.observation {
		if key.host != host || entry.samples == 0 {
			continue
		}
		if now.Sub(entry.updatedAt) < 30*time.Second {
			return true
		}
	}
	return false
}
