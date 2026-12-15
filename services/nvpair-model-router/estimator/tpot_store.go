// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"encoding/json"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

// Layer names reported by /status. The order of the constants is the order the
// lookup consults them, freshest evidence first.
const (
	tpotSourceObservation = "observation"
	tpotSourceProbe       = "probe"
	tpotSourcePersisted   = "persisted"
	tpotSourceTable       = "table"
	tpotSourceConfig      = "config"
	tpotSourceFallback    = "fallback"
)

// Sample acceptance limits. A one-token reply reports a decode time near zero
// (Ollama has been seen to answer eval_duration:1000 for one token), and a very
// short reply says almost nothing about the rate, so both are refused rather
// than averaged into the estimate.
const (
	minSampleTokens = 4
	minSampleNanos  = int64(50 * time.Millisecond)
	minTpot         = 500 * time.Microsecond
	// outlierFactor bounds how far one sample may sit from the bucket's previous
	// value before it is held back.
	outlierFactor = 4
	// outlierResets is how many consecutive refusals mean the rate really did
	// change. Without a reset a genuine step (a co-resident model) would lock the
	// bucket at a value no new sample could ever replace.
	outlierResets = 3
	// outlierResetWindow rate-limits resets so a burst of junk cannot keep
	// resetting the bucket.
	outlierResetWindow = 10 * time.Minute
	persistedMaxAge    = 24 * time.Hour
)

// tpotKey identifies one engine's model on one host.
type tpotKey struct {
	host   string
	engine string
	model  string
}

// bucket is one measured level, smoothed across samples of the same kind.
type bucket struct {
	value       time.Duration
	samples     int
	updatedAt   time.Time
	gpuPercent  int
	rejected    int
	lastReject  time.Time
	lastReset   time.Time
	lastRejectK string
}

// persistedEntry is one line of the on-disk state.
type persistedEntry struct {
	Host       string `json:"host"`
	Engine     string `json:"engine"`
	Model      string `json:"model"`
	TpotNanos  int64  `json:"tpotNanos"`
	Source     string `json:"source"`
	GPUPercent int    `json:"gpuPercent"`
	UpdatedAt  int64  `json:"updatedAt"`
}

type persistedState struct {
	Version int              `json:"version"`
	Entries []persistedEntry `json:"entries"`
}

// lookupRequest carries everything the caller knows about the current moment.
type lookupRequest struct {
	key tpotKey
	// observed is the per-task TPOT from the waiting snapshot, if any.
	observed time.Duration
	// table is the calibration value for the current load, if the prefill
	// service answered with one.
	table time.Duration
	// gpuBin is the host's current GPU load bucket.
	gpuBin int
	// hostIdle reports that the host has no running or queued work.
	hostIdle bool
	now      time.Time
}

// tpotLookup is what the store decided.
type tpotLookup struct {
	value  time.Duration
	source string
	age    time.Duration
}

// tpotStore holds measured rates per host and engine, plus the on-disk seed.
type tpotStore struct {
	mu sync.Mutex
	// persistMu serializes the file write itself, which two callers can reach.
	persistMu   sync.Mutex
	observation map[tpotKey]*bucket
	probe       map[tpotKey]*bucket
	persisted   map[tpotKey]persistedEntry

	observationTTL   time.Duration
	probeTTL         time.Duration
	maxTpot          time.Duration
	path             string
	dirty            bool
	rejectedByReason map[string]int
	accepted         int
	lastWrite        time.Time
	writeEvery       time.Duration
}

func newTpotStore(config Config) *tpotStore {
	store := &tpotStore{
		observation:      map[tpotKey]*bucket{},
		probe:            map[tpotKey]*bucket{},
		persisted:        map[tpotKey]persistedEntry{},
		observationTTL:   config.TpotObservationTTL,
		probeTTL:         config.TpotProbeTTL,
		maxTpot:          config.TpotMax,
		path:             config.TpotStatePath,
		rejectedByReason: map[string]int{},
		writeEvery:       time.Minute,
	}
	if store.observationTTL <= 0 {
		store.observationTTL = 120 * time.Second
	}
	if store.probeTTL <= 0 {
		store.probeTTL = 180 * time.Second
	}
	if store.maxTpot <= 0 {
		store.maxTpot = time.Second
	}
	store.load()
	return store
}

// validate decides whether a measured sample may enter a bucket.
//
// The engine's numbers are trusted only within bounds that a real engine can
// reach, and only when they fit inside the request's own wall clock. The clock
// check uses createdAt rather than the first byte: the proxy records the latter
// after the engine has already produced the first token, so a non-streaming
// reply would compare against nearly zero elapsed time.
func (s *tpotStore) validate(tokens int, decodeNanos int64, createdAt, completedAt time.Time, hasClock bool) (time.Duration, string) {
	if tokens < minSampleTokens {
		return 0, "tokens"
	}
	if decodeNanos < minSampleNanos {
		return 0, "duration"
	}
	tpot := time.Duration(decodeNanos / int64(tokens))
	if tpot < minTpot || tpot > s.maxTpot {
		return 0, "range"
	}
	if hasClock {
		wall := completedAt.Sub(createdAt)
		if wall <= 0 || time.Duration(decodeNanos) > wall+wall/10 {
			return 0, "clock"
		}
	}
	return tpot, ""
}

// record adds one measured sample. It reports whether the sample was kept, and
// why not, so /status can explain a silent absence.
func (s *tpotStore) record(key tpotKey, tpot time.Duration, source string, gpuPercent int, now time.Time) (bool, string) {
	if tpot <= 0 {
		return false, "duration"
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	target := s.bucketFor(source)
	if target == nil {
		return false, "source"
	}
	current := target[key]
	if current == nil {
		target[key] = &bucket{value: tpot, samples: 1, updatedAt: now, gpuPercent: gpuPercent}
		s.accepted++
		s.dirty = true
		return true, ""
	}
	if reason := outlierReason(current, tpot, now); reason != "" {
		s.rejectedByReason[reason]++
		return false, reason
	}
	current.value = smooth(current, tpot)
	current.samples++
	current.updatedAt = now
	current.gpuPercent = gpuPercent
	s.accepted++
	s.dirty = true
	return true, ""
}

// bucketFor maps a measurement's origin to the bucket that holds it. The idle
// probe and real traffic are kept apart on purpose: they describe different
// states, and mixing them would report a value that was never true.
func (s *tpotStore) bucketFor(source string) map[tpotKey]*bucket {
	switch source {
	case tpotSourceObservation:
		return s.observation
	case tpotSourceProbe:
		return s.probe
	default:
		return nil
	}
}

// outlierReason holds back a sample that disagrees with the bucket by more than a
// factor of four, until enough refusals in a row prove the level really moved.
func outlierReason(current *bucket, candidate time.Duration, now time.Time) string {
	if current.samples == 0 || current.value <= 0 {
		return ""
	}
	ratio := float64(candidate) / float64(current.value)
	if ratio >= 1.0/outlierFactor && ratio <= outlierFactor {
		if current.rejected > 0 {
			current.rejected = 0
		}
		return ""
	}
	current.rejected++
	current.lastReject = now
	if current.rejected >= outlierResets && now.Sub(current.lastReset) > outlierResetWindow {
		// The level changed for real. Adopt the new sample and start over so the
		// next contradictory sample is judged against it.
		current.value = candidate
		current.samples = 1
		current.rejected = 0
		current.lastReset = now
		current.updatedAt = now
		return ""
	}
	return "outlier"
}

// smooth applies an exponential average, except for the first samples, where a
// median keeps a single noisy reply from setting the level.
func smooth(current *bucket, candidate time.Duration) time.Duration {
	const alpha = 0.3
	switch current.samples {
	case 0:
		return candidate
	case 1:
		return (current.value + candidate) / 2
	default:
		return time.Duration(float64(current.value)*(1-alpha) + float64(candidate)*alpha)
	}
}

// lookup resolves the rate this request should use, and says where it came from.
func (s *tpotStore) lookup(req lookupRequest) tpotLookup {
	now := req.now
	if now.IsZero() {
		now = time.Now()
	}
	if req.observed > 0 {
		return tpotLookup{value: req.observed, source: tpotSourceObservation}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if entry, ok := s.fresh(s.observation, req.key, now, s.observationTTL); ok {
		return tpotLookup{value: entry.value, source: tpotSourceObservation, age: now.Sub(entry.updatedAt)}
	}
	// The probe measures an idle engine. Using it while the host is busy would
	// report an idle rate for a loaded node, which is the one error that always
	// favours the wrong host, so a busy host falls through to the table.
	if req.hostIdle {
		if entry, ok := s.fresh(s.probe, req.key, now, s.probeTTL); ok {
			return tpotLookup{value: entry.value, source: tpotSourceProbe, age: now.Sub(entry.updatedAt)}
		}
	}
	if entry, ok := s.persistedEntry(req.key, req.gpuBin, now); ok {
		return tpotLookup{value: time.Duration(entry.TpotNanos), source: tpotSourcePersisted,
			age: now.Sub(time.Unix(0, entry.UpdatedAt))}
	}
	if req.table > 0 {
		return tpotLookup{value: req.table, source: tpotSourceTable}
	}
	return tpotLookup{source: tpotSourceFallback}
}

// fresh returns a bucket entry that is still within its time to live.
func (s *tpotStore) fresh(from map[tpotKey]*bucket, key tpotKey, now time.Time, ttl time.Duration) (*bucket, bool) {
	entry := from[key]
	if entry == nil || entry.samples == 0 || entry.value <= 0 {
		return nil, false
	}
	if ttl > 0 && now.Sub(entry.updatedAt) > ttl {
		return nil, false
	}
	return entry, true
}

// persistedEntry returns a stored measurement only while it still describes this
// host's load: a value measured when the machine was idle must not override a
// calibration value for a busy machine.
func (s *tpotStore) persistedEntry(key tpotKey, gpuBin int, now time.Time) (persistedEntry, bool) {
	entry, ok := s.persisted[key]
	if !ok || entry.TpotNanos <= 0 {
		return persistedEntry{}, false
	}
	if age := now.Sub(time.Unix(0, entry.UpdatedAt)); age > persistedMaxAge {
		return persistedEntry{}, false
	}
	// An idle measurement must never answer for a known loaded machine, and one
	// taken without load telemetry cannot be matched to a known load. When neither
	// side knows the load there is nothing to contradict, so the measurement stands.
	if gpuBin >= 0 {
		if entry.GPUPercent < 0 || absInt(gpuBin-entry.GPUPercent/10) > 1 {
			return persistedEntry{}, false
		}
	}
	return entry, true
}

func absInt(value int) int {
	if value < 0 {
		return -value
	}
	return value
}

// snapshot records the buckets for /status.
type tpotStatus struct {
	Source     string  `json:"source"`
	AgeSeconds int64   `json:"ageSeconds"`
	ValueMs    float64 `json:"valueMs"`
	Samples    int     `json:"samples"`
	Rejected   int     `json:"rejected"`
	Bucket     string  `json:"bucket"`
}

func (s *tpotStore) status(keys []tpotKey, now time.Time) map[string]tpotStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]tpotStatus, len(keys))
	for _, key := range keys {
		name := key.host + "/" + key.engine + "/" + key.model
		for source, from := range map[string]map[tpotKey]*bucket{
			tpotSourceObservation: s.observation,
			tpotSourceProbe:       s.probe,
		} {
			entry := from[key]
			if entry == nil || entry.samples == 0 {
				continue
			}
			out[name] = tpotStatus{
				Source:     source,
				AgeSeconds: int64(now.Sub(entry.updatedAt).Seconds()),
				ValueMs:    float64(entry.value) / float64(time.Millisecond),
				Samples:    entry.samples,
				Rejected:   entry.rejected,
				Bucket:     source,
			}
			break
		}
	}
	return out
}

// statusAll lists every measured level, for /status.
func (s *tpotStore) statusAll(now time.Time) map[string]tpotStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := map[string]tpotStatus{}
	collect := func(source string, from map[tpotKey]*bucket) {
		for key, entry := range from {
			if entry == nil || entry.samples == 0 {
				continue
			}
			out[key.host+"/"+key.engine+"/"+key.model] = tpotStatus{
				Source:     source,
				AgeSeconds: int64(now.Sub(entry.updatedAt).Seconds()),
				ValueMs:    float64(entry.value) / float64(time.Millisecond),
				Samples:    entry.samples,
				Rejected:   entry.rejected,
				Bucket:     source,
			}
		}
	}
	collect(tpotSourceObservation, s.observation)
	collect(tpotSourceProbe, s.probe)
	return out
}

// dirtyForWrite reports whether the state file should be rewritten now.
func (s *tpotStore) dirtyForWrite(now time.Time) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.dirty || s.path == "" {
		return false
	}
	if now.Sub(s.lastWrite) < s.writeEvery {
		return false
	}
	return true
}

// markWritten clears the dirty flag and records when the write happened. It is
// separate from dirtyForWrite so a failed write keeps the state pending.
func (s *tpotStore) markWritten(now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.dirty = false
	s.lastWrite = now
}

// persist writes the measured levels. Only measurements are stored: writing the
// configuration back would just move a calibration value into another file.
func (s *tpotStore) persist(now time.Time) error {
	if s.path == "" || s.path == "none" {
		return nil
	}
	s.mu.Lock()
	byKey := make(map[tpotKey]persistedEntry, len(s.observation)+len(s.probe))
	// The probe is written first so a real observation wins for the same key:
	// two entries would let an idle rate overwrite a measured one on reload.
	for key, entry := range s.probe {
		byKey[key] = persistedEntry{Host: key.host, Engine: key.engine, Model: key.model,
			TpotNanos: int64(entry.value), Source: tpotSourceProbe, GPUPercent: entry.gpuPercent,
			UpdatedAt: entry.updatedAt.UnixNano()}
	}
	for key, entry := range s.observation {
		byKey[key] = persistedEntry{Host: key.host, Engine: key.engine, Model: key.model,
			TpotNanos: int64(entry.value), Source: tpotSourceObservation, GPUPercent: entry.gpuPercent,
			UpdatedAt: entry.updatedAt.UnixNano()}
	}
	entries := make([]persistedEntry, 0, len(byKey))
	for _, entry := range byKey {
		entries = append(entries, entry)
	}
	s.mu.Unlock()

	s.persistMu.Lock()
	defer s.persistMu.Unlock()
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].Host != entries[j].Host {
			return entries[i].Host < entries[j].Host
		}
		if entries[i].Engine != entries[j].Engine {
			return entries[i].Engine < entries[j].Engine
		}
		return entries[i].Model < entries[j].Model
	})
	payload, err := json.Marshal(persistedState{Version: 1, Entries: entries})
	if err != nil {
		return err
	}
	temporary := s.path + ".tmp"
	if err := os.WriteFile(temporary, payload, 0o600); err != nil {
		return err
	}
	return os.Rename(temporary, s.path)
}

// load seeds the store from disk, ignoring anything it cannot trust.
func (s *tpotStore) load() {
	if s.path == "" || s.path == "none" {
		return
	}
	payload, err := os.ReadFile(s.path)
	if err != nil {
		if !os.IsNotExist(err) {
			slog.Warn("tpot state unreadable; starting from scratch", "path", s.path, "error", err)
		}
		return
	}
	var state persistedState
	if err := json.Unmarshal(payload, &state); err != nil {
		slog.Warn("tpot state corrupted; starting from scratch", "path", s.path, "error", err)
		return
	}
	for _, entry := range state.Entries {
		if entry.TpotNanos <= 0 {
			continue
		}
		key := tpotKey{host: entry.Host, engine: entry.Engine, model: entry.Model}
		s.persisted[key] = entry
	}
}

// sampleKey normalises the model name the way the estimator scores it, so a
// measurement taken under the engine's spelling still answers a registry name.
func sampleKey(host, engine, model string) tpotKey {
	return tpotKey{host: host, engine: engine, model: registryName(model)}
}

// finiteTpot guards against a NaN slipping through division elsewhere.
func finiteTpot(value time.Duration) bool {
	seconds := value.Seconds()
	return !math.IsNaN(seconds) && !math.IsInf(seconds, 0) && value > 0
}

// noteRejection records why a sample was refused, so /status can explain a level
// that never updates.
func (s *tpotStore) noteRejection(reason string) {
	if reason == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rejectedByReason[reason]++
}

// counters reports how many samples entered the store and why others did not.
func (s *tpotStore) counters() (int, map[string]int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]int, len(s.rejectedByReason))
	for reason, count := range s.rejectedByReason {
		out[reason] = count
	}
	return s.accepted, out
}

// allKeys lists every key the store knows about, measured or persisted.
func (s *tpotStore) allKeys() []tpotKey {
	s.mu.Lock()
	defer s.mu.Unlock()
	seen := map[tpotKey]bool{}
	keys := make([]tpotKey, 0, len(s.observation)+len(s.probe)+len(s.persisted))
	for _, from := range []map[tpotKey]*bucket{s.observation, s.probe} {
		for key := range from {
			if !seen[key] {
				seen[key] = true
				keys = append(keys, key)
			}
		}
	}
	for key := range s.persisted {
		if !seen[key] {
			seen[key] = true
			keys = append(keys, key)
		}
	}
	return keys
}

// bucketStats reports one bucket's sample count and value for a key.
func (s *tpotStore) bucketStats(key tpotKey, source string) (tpotStatus, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	from := s.bucketFor(source)
	if from == nil {
		return tpotStatus{}, false
	}
	entry := from[key]
	if entry == nil || entry.samples == 0 {
		return tpotStatus{}, false
	}
	return tpotStatus{
		Source:   source,
		ValueMs:  float64(entry.value) / float64(time.Millisecond),
		Samples:  entry.samples,
		Rejected: entry.rejected,
		Bucket:   source,
	}, true
}
