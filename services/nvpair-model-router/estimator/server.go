// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"time"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// maxScoringRequest bounds one scoring request. It carries the inference
// request body.
const maxScoringRequest = 16 << 20

type estimateResponse struct {
	Lambda    float64             `json:"lambda"`
	Estimates map[string]estimate `json:"estimates"`
}

type statusResponse struct {
	QualityURL    string  `json:"qualityUrl"`
	QualityReady  bool    `json:"qualityReady"`
	Lambda        float64 `json:"lambda"`
	DecodeSeconds float64 `json:"decodeSeconds"`
	// DecodeEnabled reports whether the constant above is a fallback or the only
	// decode time the estimator has.
	DecodeEnabled bool `json:"decodeEnabled"`
	// Tpot lists the measured per-token decode times and where they came from.
	Tpot map[string]tpotStatus `json:"tpot,omitempty"`
	// TpotAccepted and TpotRejected explain whether the levels are moving.
	TpotAccepted int            `json:"tpotAccepted"`
	TpotRejected map[string]int `json:"tpotRejected,omitempty"`
	Hosts        []hostStatus   `json:"hosts"`
}

// Server holds the estimator's running state: the scoring endpoint the proxy
// calls and the node and workload records the broker sends.
type Server struct {
	config  Config
	service *Service
	state   *state
	quality *qualityClient
	prober  *engineProber
}

func NewServer(config Config, speeds speedRegistry) (*Server, error) {
	st := newState()
	quality := newQualityClient(config.QualityURL)
	service, err := newService(config, speeds, quality, st)
	if err != nil {
		return nil, err
	}
	return &Server{config: config, service: service, state: st, quality: quality,
		prober: newEngineProber(config, st, service.decode.store)}, nil
}

// KeepWarm loads the quality predictor's encoder before the first request
// needs it. It returns when ctx ends.
func (s *Server) KeepWarm(ctx context.Context) {
	go s.prober.run(ctx)
	go s.persistTpot(ctx)
	s.quality.keepWarm(ctx)
}

// persistTpot writes measured rates while the process runs, so a restart keeps
// what this host learned about itself, and flushes once on shutdown.
func (s *Server) persistTpot(ctx context.Context) {
	store := s.service.decode.store
	if store == nil || store.path == "" {
		return
	}
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			if err := store.persist(time.Now()); err != nil {
				slog.Warn("tpot state not written at shutdown", "error", err)
			}
			return
		case now := <-ticker.C:
			if !store.dirtyForWrite(now) {
				continue
			}
			if err := store.persist(now); err != nil {
				// Keep the state pending: the next tick retries, and a failed
				// write must not look like a completed one.
				slog.Warn("tpot state not written", "error", err)
				continue
			}
			store.markWritten(now)
		}
	}
}

// Handler serves the scoring endpoint on every path, because the proxy posts
// to the address in NVPAIR_ESTIMATES_URL as it is written. GET /status reports
// whether the quality predictor has answered and which hosts the broker has
// sent.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == tpotPath:
			s.handleTpot(w, r)
		case r.Method == http.MethodPost:
			s.handleEstimate(w, r)
		case r.Method == http.MethodGet && r.URL.Path == "/status":
			accepted, rejected := s.tpotCounters()
			writeJSON(w, http.StatusOK, statusResponse{
				QualityURL:    s.config.QualityURL,
				QualityReady:  s.quality.ready(),
				Lambda:        s.config.Lambda,
				DecodeSeconds: s.config.Decode.Seconds(),
				DecodeEnabled: s.service.decode.enabled(),
				Tpot:          s.service.tpotStatus(time.Now()),
				TpotAccepted:  accepted,
				TpotRejected:  rejected,
				Hosts:         s.state.status(time.Now()),
			})
		default:
			http.NotFound(w, r)
		}
	})
}

func (s *Server) handleEstimate(w http.ResponseWriter, r *http.Request) {
	var request estimateRequest
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxScoringRequest)).Decode(&request)
	var tooLarge *http.MaxBytesError
	switch {
	case errors.As(err, &tooLarge):
		writeError(w, http.StatusRequestEntityTooLarge, "the scoring request is larger than 16 MB")
		return
	case err != nil:
		writeError(w, http.StatusBadRequest, "the scoring request is not valid JSON")
		return
	}

	estimates, err := s.service.estimate(r.Context(), request)
	switch {
	case errors.Is(err, errInvalidRequest):
		writeError(w, http.StatusBadRequest, err.Error())
	case err != nil:
		if r.Context().Err() == nil {
			slog.Warn("request cannot be scored", "engine", request.Engine, "hosts", len(request.Hosts), "reason", err)
		}
		writeError(w, http.StatusServiceUnavailable, "the request cannot be scored right now")
	default:
		writeJSON(w, http.StatusOK, estimateResponse{Lambda: s.config.Lambda, Estimates: estimates})
	}
}

// ApplyNotification updates the estimator's records with one notification from
// the broker. A notification that carries no state the estimator reads is
// ignored.
func (s *Server) ApplyNotification(method string, params json.RawMessage) error {
	now := time.Now()
	switch method {
	case "discovery:nodes-changed":
		var nodes []availableNode
		if err := json.Unmarshal(params, &nodes); err != nil {
			return fmt.Errorf("read %s: %w", method, err)
		}
		s.state.applyNodes(nodes, now)
	case schedulerwire.MethodTelemetry:
		var telemetry noderec.NodeTelemetry
		if err := json.Unmarshal(params, &telemetry); err != nil {
			return fmt.Errorf("read %s: %w", method, err)
		}
		s.state.applyTelemetry(telemetry, now)
	case "workloads:upsert":
		var payload struct {
			WorkloadInfo workloadInfo `json:"workloadInfo"`
		}
		if err := json.Unmarshal(params, &payload); err != nil {
			return fmt.Errorf("read %s: %w", method, err)
		}
		s.state.upsertWorkload(payload.WorkloadInfo, now)
	case "workloads:remove":
		var payload struct {
			WorkloadID     string `json:"workloadId"`
			OriginatedFrom string `json:"originatedFrom"`
		}
		if err := json.Unmarshal(params, &payload); err != nil {
			return fmt.Errorf("read %s: %w", method, err)
		}
		s.state.removeWorkload(payload.WorkloadID, payload.OriginatedFrom)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(value); err != nil {
		slog.Debug("write HTTP response failed", "error", err)
	}
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, struct {
		Error string `json:"error"`
	}{message})
}

// tpotPath is where a proxy reports what an engine's own counters said about a
// finished request. It is a separate path because the scoring endpoint answers
// every POST and has a much larger body limit.
const tpotPath = "/tpot"

// maxTpotSample bounds a sample body. A report is a handful of numbers; anything
// larger is not a report.
const maxTpotSample = 64 << 10

// tpotSample is one engine measurement as the proxy saw it.
type tpotSample struct {
	Host              string `json:"host"`
	Engine            string `json:"engine"`
	Model             string `json:"model"`
	GeneratedTokens   int    `json:"generatedTokens"`
	DecodeNanos       int64  `json:"decodeNanos"`
	CreatedAtMillis   int64  `json:"createdAtMillis"`
	CompletedAtMillis int64  `json:"completedAtMillis"`
}

// handleTpot records one measured decode rate.
//
// The endpoint changes scoring for every host, so it is confined to loopback like
// the scoring endpoint itself. A sample is validated before it can influence a
// decision, and a rejected one is acknowledged: the reporter cannot act on it.
func (s *Server) handleTpot(w http.ResponseWriter, r *http.Request) {
	body := http.MaxBytesReader(w, r.Body, maxTpotSample)
	var sample tpotSample
	if err := json.NewDecoder(body).Decode(&sample); err != nil {
		http.Error(w, "invalid sample", http.StatusBadRequest)
		return
	}
	if sample.Host == "" || sample.Engine == "" || sample.Model == "" {
		http.Error(w, "host, engine and model are required", http.StatusBadRequest)
		return
	}
	store := s.service.decode.store
	if store == nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	created := time.UnixMilli(sample.CreatedAtMillis)
	completed := time.UnixMilli(sample.CompletedAtMillis)
	if sample.CreatedAtMillis == 0 {
		created = time.Time{}
	}
	if sample.CompletedAtMillis == 0 {
		completed = time.Time{}
	}
	// A sample without timestamps cannot be checked against its request, and a
	// report that cannot be checked is refused rather than trusted.
	tpot, reason := store.validate(sample.GeneratedTokens, sample.DecodeNanos, created, completed,
		sample.CreatedAtMillis != 0 && sample.CompletedAtMillis != 0)
	if reason != "" {
		store.noteRejection(reason)
		slog.Debug("decode sample rejected", "host", sample.Host, "engine", sample.Engine,
			"model", sample.Model, "reason", reason)
		w.WriteHeader(http.StatusNoContent)
		return
	}
	gpuPercent := -1
	if view, ok := s.state.view(sample.Host, sample.Engine); ok && view.gpuKnown {
		gpuPercent = int(view.gpuPercent)
	}
	store.record(sampleKey(sample.Host, sample.Engine, sample.Model), tpot, tpotSourceObservation, gpuPercent, time.Now())
	w.WriteHeader(http.StatusNoContent)
}

// tpotCounters reports the accepted sample count and the rejection reasons.
func (s *Server) tpotCounters() (int, map[string]int) {
	if s.service.decode == nil || s.service.decode.store == nil {
		return 0, nil
	}
	return s.service.decode.store.counters()
}

// FlushTpot writes the measured rates and waits for the write, so a shutdown does
// not lose what the host learned. The periodic writer is not joined by main, so
// the final write has to be synchronous.
func (s *Server) FlushTpot() {
	if s.service == nil || s.service.decode == nil || s.service.decode.store == nil {
		return
	}
	if err := s.service.decode.store.persist(time.Now()); err != nil {
		slog.Warn("tpot state not written at shutdown", "error", err)
	}
}
