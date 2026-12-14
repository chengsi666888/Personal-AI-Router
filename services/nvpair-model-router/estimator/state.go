// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package estimator scores a request on each host the proxy may send it to.
// It keeps the node and workload state the broker forwards, and answers each
// scoring request with a predicted quality and four latency stages per host.
package estimator

import (
	"cmp"
	"slices"
	"sync"
	"time"

	prediction "nvpair-latency-prediction"
	"nvpair-shared/noderec"
)

// availableNode holds the discovery fields the estimator reads. The broker
// sends its full node record and the other fields are ignored.
type availableNode struct {
	HostUUID       string              `json:"hostUuid"`
	ModelsByEngine map[string][]string `json:"modelsByEngine"`
	LoadedByEngine map[string][]string `json:"loadedByEngine"`
}

// workloadInfo is the Workload record carried by workloads:upsert. The
// timestamps are epoch milliseconds.
type workloadInfo struct {
	ID             string   `json:"id"`
	Model          string   `json:"model"`
	Engine         string   `json:"engine"`
	RunID          string   `json:"runId"`
	Seq            int64    `json:"seq"`
	State          string   `json:"state"`
	OriginatedFrom string   `json:"originatedFrom"`
	ScheduledOn    string   `json:"scheduledOn"`
	CreatedAt      *float64 `json:"createdAt"`
	StartedAt      *float64 `json:"startedAt"`
	CompletedAt    *float64 `json:"completedAt"`
}

const (
	stateQueued  = "queued"
	stateRunning = "running"
)

// workloadKey identifies a workload the way the broker does: by the node that
// submitted it, the engine, the proxy run and the request ID.
type workloadKey struct{ origin, engine, run, id string }

type hostState struct {
	observedAt     time.Time
	modelsByEngine map[string][]string
	loadedByEngine map[string][]string
	cpuPercent     *uint32
	gpuPercent     uint32
	gpuSampledAt   time.Time
}

type state struct {
	mu        sync.RWMutex
	hosts     map[string]*hostState
	workloads map[workloadKey]prediction.Workload
	// lastActivity remembers when each host last carried a request, so an idle
	// probe only runs while the node is actually in use.
	lastActivity map[string]time.Time
}

func newState() *state {
	return &state{
		hosts:        make(map[string]*hostState),
		workloads:    make(map[workloadKey]prediction.Workload),
		lastActivity: make(map[string]time.Time),
	}
}

// applyNodes replaces the node set with one discovery snapshot, so a host
// missing from the snapshot is forgotten. The snapshot is the only source of
// which models each host has loaded, which makes its arrival time the
// observation time of that list.
func (s *state) applyNodes(nodes []availableNode, now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()

	hosts := make(map[string]*hostState, len(nodes))
	for _, node := range nodes {
		if node.HostUUID == "" {
			continue
		}
		current := &hostState{
			observedAt:     now,
			modelsByEngine: node.ModelsByEngine,
			loadedByEngine: node.LoadedByEngine,
		}
		if previous := s.hosts[node.HostUUID]; previous != nil {
			current.cpuPercent = previous.cpuPercent
			current.gpuPercent, current.gpuSampledAt = previous.gpuPercent, previous.gpuSampledAt
		}
		hosts[node.HostUUID] = current
	}
	s.hosts = hosts
}

func (s *state) applyTelemetry(telemetry noderec.NodeTelemetry, now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	host, ok := s.hosts[telemetry.HostUUID]
	if !ok {
		return
	}
	if !telemetry.TelemetryValid || telemetry.GPUUtilizationPct > 100 || telemetry.MSSince < 0 || telemetry.MSSince > 10000 {
		host.cpuPercent, host.gpuSampledAt = nil, time.Time{}
		return
	}
	host.cpuPercent = telemetry.CPUUtilizationPct
	host.gpuPercent, host.gpuSampledAt = telemetry.GPUUtilizationPct, now.Add(-time.Duration(telemetry.MSSince)*time.Millisecond)
}

// upsertWorkload stores an active workload. A workload that has finished is
// forgotten instead of kept: it no longer occupies its host, and the estimator
// does not read history.
func (s *state) upsertWorkload(info workloadInfo, now time.Time) {
	key := workloadKey{info.OriginatedFrom, info.Engine, info.RunID, info.ID}
	s.mu.Lock()
	defer s.mu.Unlock()
	// Record the activity first: a completed workload is not active, but it is
	// the most recent evidence that this host carried a request.
	s.noteActivityLocked(info.ScheduledOn, now)
	if info.State != stateQueued && info.State != stateRunning {
		delete(s.workloads, key)
		return
	}
	s.workloads[key] = prediction.Workload{
		OriginatedFrom: info.OriginatedFrom,
		Engine:         info.Engine,
		RunID:          info.RunID,
		ID:             info.ID,
		Seq:            info.Seq,
		Model:          info.Model,
		State:          info.State,
		ScheduledOn:    info.ScheduledOn,
		CreatedAt:      epochTime(info.CreatedAt, now),
		StartedAt:      epochTimePtr(info.StartedAt),
		CompletedAt:    epochTimePtr(info.CompletedAt),
	}
}

// removeWorkload forgets every record of one request, whichever engine or
// proxy run it was last assigned to.
func (s *state) removeWorkload(id, origin string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for key := range s.workloads {
		if key.id == id && key.origin == origin {
			delete(s.workloads, key)
		}
	}
}

// hostView is one host's state as of the moment of the call.
type hostView struct {
	observedAt     time.Time
	modelsByEngine map[string][]string
	loadedByEngine map[string][]string
	// gpuPercent is the last sampled utilization, used to tell whether a stored
	// rate still describes this host's load.
	cpuPercent *uint32
	gpuPercent uint32
	// hostIdle reports that no engine on this host has work. An idle probe
	// measures one engine, but the GPU is shared, so the decision needs the host.
	hostIdle bool
	// gpuKnown reports whether gpuPercent came from a sample; zero utilization and
	// no telemetry are different claims.
	gpuKnown bool
	// workloads are the queued and running ones on this host for one engine,
	// oldest first.
	workloads []prediction.Workload
}

func (s *state) view(host, engine string) (hostView, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	stored, ok := s.hosts[host]
	if !ok {
		return hostView{}, false
	}
	view := hostView{
		observedAt:     stored.observedAt,
		modelsByEngine: stored.modelsByEngine,
		loadedByEngine: stored.loadedByEngine,
		gpuPercent:     stored.gpuPercent,
		gpuKnown:       time.Since(stored.gpuSampledAt) <= 10*time.Second,
		cpuPercent:     stored.cpuPercent,
		hostIdle:       true,
	}
	for _, workload := range s.workloads {
		if workload.ScheduledOn != host {
			continue
		}
		view.hostIdle = false
		if workload.Engine == engine {
			view.workloads = append(view.workloads, workload)
		}
	}
	slices.SortStableFunc(view.workloads, func(a, b prediction.Workload) int {
		return a.CreatedAt.Compare(b.CreatedAt)
	})
	return view, true
}

// hostStatus is one host in the estimator's status response.
type hostStatus struct {
	Host                string `json:"host"`
	AdvertisedModels    int    `json:"advertisedModels"`
	LoadedModels        int    `json:"loadedModels"`
	GPUUtilizationPct   uint32 `json:"gpuUtilizationPercent"`
	ActiveWorkloads     int    `json:"activeWorkloads"`
	SecondsSinceNodes   int64  `json:"secondsSinceNodeSnapshot"`
	SecondsSinceGPUSamp int64  `json:"secondsSinceGpuSample"`
}

func (s *state) status(now time.Time) []hostStatus {
	s.mu.RLock()
	defer s.mu.RUnlock()

	status := make([]hostStatus, 0, len(s.hosts))
	for host, stored := range s.hosts {
		entry := hostStatus{
			Host:              host,
			GPUUtilizationPct: stored.gpuPercent,
			SecondsSinceNodes: int64(now.Sub(stored.observedAt).Seconds()),
		}
		for _, models := range stored.modelsByEngine {
			entry.AdvertisedModels += len(models)
		}
		for _, models := range stored.loadedByEngine {
			entry.LoadedModels += len(models)
		}
		if !stored.gpuSampledAt.IsZero() {
			entry.SecondsSinceGPUSamp = int64(now.Sub(stored.gpuSampledAt).Seconds())
		}
		for _, workload := range s.workloads {
			if workload.ScheduledOn == host {
				entry.ActiveWorkloads++
			}
		}
		status = append(status, entry)
	}
	slices.SortFunc(status, func(a, b hostStatus) int { return cmp.Compare(a.Host, b.Host) })
	return status
}

func epochTime(milliseconds *float64, fallback time.Time) time.Time {
	if at := epochTimePtr(milliseconds); at != nil {
		return *at
	}
	return fallback
}

func epochTimePtr(milliseconds *float64) *time.Time {
	if milliseconds == nil || *milliseconds <= 0 {
		return nil
	}
	at := time.UnixMilli(int64(*milliseconds))
	return &at
}

// hostBusy reports whether any engine on this host has queued or running work.
//
// Probing a busy host would compete with the very requests whose latency it is
// meant to describe, and its measurement would include that interference.
func (s *state) hostBusy(host string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, workload := range s.workloads {
		if workload.ScheduledOn == host {
			return true
		}
	}
	return false
}

// lastActivityAt reports when this host last carried a request. A zero time means
// nothing is known, which a probe treats as idle.
func (s *state) lastActivityAt(host string) time.Time {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lastActivity[host]
}

// noteActivity records that a host carried a request now.
func (s *state) noteActivity(host string, now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.noteActivityLocked(host, now)
}

// noteActivityLocked is the same write for callers that already hold the lock.
func (s *state) noteActivityLocked(host string, now time.Time) {
	if host == "" {
		return
	}
	s.lastActivity[host] = now
}
