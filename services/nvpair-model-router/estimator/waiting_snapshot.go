// SPDX-License-Identifier: Apache-2.0
package estimator

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"time"

	prediction "nvpair-latency-prediction"
	"nvpair-latency-prediction/latency-prediction/waiting"
)

// The observation adapter returns one current queue and predictions for the
// tasks in it. Durations use Go duration units (nanoseconds).
type taskPrediction struct {
	DecodeElapsed                              *time.Duration
	Key                                        waiting.TaskKey
	Prefill, Decode, TPOT, HistoricalRemaining *time.Duration
	ExpectedTokens                             *float64
}

// SplashCounters are sampled together from one /metrics response.
// The adapter captures Before immediately before dispatch on an idle instance.
type SplashCounters struct {
	Submitted, OutputTokens      *int
	Decoding, Prefilling, Queued *int
}

type SplashProgress struct {
	Key             waiting.TaskKey
	Before, Current SplashCounters
}

func (p *SplashProgress) generated() *int {
	before, current := p.Before, p.Current
	for _, sample := range []SplashCounters{before, current} {
		if sample.Submitted == nil || sample.OutputTokens == nil || sample.Decoding == nil ||
			sample.Prefilling == nil || sample.Queued == nil || *sample.Submitted < 0 ||
			*sample.OutputTokens < 0 || *sample.Prefilling != 0 || *sample.Queued != 0 {
			return nil
		}
	}
	if *before.Decoding != 0 || *current.Decoding != 1 || *current.Submitted-*before.Submitted != 1 ||
		*current.OutputTokens < *before.OutputTokens {
		return nil
	}
	n := *current.OutputTokens - *before.OutputTokens
	return &n
}

type waitingSnapshot struct {
	SplashProgress   *SplashProgress
	HostUUID, Engine string
	K                int
	Running          []waiting.RunningTask
	Queued           []waiting.TaskKey
	Predictions      []taskPrediction
	decode           *decodeEstimator
	workloads        []prediction.Workload
	records          map[waiting.TaskKey]taskPrediction
}

func fetchWaiting(ctx context.Context, host, engine string) (*waitingSnapshot, error) {
	endpoint := os.Getenv("NVPAIR_WAITING_URL")
	if endpoint == "" {
		return nil, waiting.ErrWaitingUnavailable
	}
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, err
	}
	q := u.Query()
	q.Set("hostUUID", host)
	q.Set("engine", engine)
	u.RawQuery = q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%w: queue HTTP %d", waiting.ErrWaitingUnavailable, resp.StatusCode)
	}
	var snapshot waitingSnapshot
	if err := json.NewDecoder(resp.Body).Decode(&snapshot); err != nil {
		return nil, err
	}
	return &snapshot, nil
}

func (s *waitingSnapshot) ReadQueue(_ context.Context, host, engine string) (int, []waiting.RunningTask, []waiting.TaskKey, error) {
	if host != s.HostUUID || engine != s.Engine || s.Running == nil || s.Queued == nil {
		return 0, nil, nil, waiting.ErrWaitingUnavailable
	}
	if p := s.SplashProgress; p != nil && s.K == 1 && len(s.Running) == 1 && len(s.Queued) == 0 {
		task := &s.Running[0]
		if task.Key == p.Key && task.Phase == "decode" && task.GeneratedTokens == nil {
			task.GeneratedTokens = p.generated()
		}
	}
	s.records = make(map[waiting.TaskKey]taskPrediction, len(s.Predictions))
	for _, r := range s.Predictions {
		if _, ok := s.records[r.Key]; ok {
			return 0, nil, nil, waiting.ErrWaitingUnavailable
		}
		s.records[r.Key] = r
	}
	if s.decode != nil {
		for _, job := range s.workloads {
			if job.ScheduledOn != host || job.Engine != engine {
				continue
			}
			key := waiting.TaskKey{OriginatedFrom: job.OriginatedFrom, Engine: engine, RunID: job.RunID, ID: job.ID}
			tokens, rate, ok := s.decode.lookupTask(key, sampleKey(host, engine, job.Model))
			if !ok {
				continue
			}
			record := s.records[key]
			if record.TPOT != nil && *record.TPOT > 0 {
				rate = *record.TPOT
			}
			duration := decodeDuration(tokens, rate)
			if duration <= 0 {
				return 0, nil, nil, waiting.ErrWaitingUnavailable
			}
			if elapsed := record.DecodeElapsed; elapsed != nil && *elapsed >= 0 && *elapsed < duration {
				remaining := duration - *elapsed
				record.HistoricalRemaining = &remaining
			}
			record.Key = key
			record.ExpectedTokens = &tokens
			record.TPOT = &rate
			record.Decode = &duration
			s.records[key] = record
		}
	}
	return s.K, s.Running, s.Queued, nil
}
func observedDuration(d *time.Duration) (time.Duration, error) {
	if d == nil {
		return 0, waiting.ErrWaitingUnavailable
	}
	return *d, nil
}
func (s *waitingSnapshot) LookupPrefill(_ context.Context, k waiting.TaskKey, _ string) (time.Duration, error) {
	return observedDuration(s.records[k].Prefill)
}
func (s *waitingSnapshot) LookupFullDecode(_ context.Context, k waiting.TaskKey, _ string) (time.Duration, error) {
	return observedDuration(s.records[k].Decode)
}
func (s *waitingSnapshot) LookupHistoricalRemaining(_ context.Context, k waiting.TaskKey, _ string) (time.Duration, error) {
	return observedDuration(s.records[k].HistoricalRemaining)
}
func (s *waitingSnapshot) LookupDecodeProgressEstimate(_ context.Context, k waiting.TaskKey, _ string) (float64, time.Duration, error) {
	r := s.records[k]
	if r.ExpectedTokens == nil || r.TPOT == nil {
		return 0, 0, waiting.ErrWaitingUnavailable
	}
	return *r.ExpectedTokens, *r.TPOT, nil
}
