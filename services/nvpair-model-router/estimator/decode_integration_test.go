// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	prediction "nvpair-latency-prediction"
	"nvpair-latency-prediction/latency-prediction/waiting"
)

// failingPredictor refuses every prediction, standing in for an unusable model.
type failingPredictor struct{}

func (failingPredictor) PredictBucket(context.Context, string) (int, error) {
	return 0, errors.New("model unavailable")
}

// withDecode replaces the service's estimator with one driven by predictor, so
// the tests control the predicted bucket without loading a model.
func withDecode(svc *Service, predictor *recordingPredictor, centers []int, tableTPOT map[string]time.Duration) {
	svc.decode = &decodeEstimator{
		predictor: predictor,
		centers:   centers,
		fallback:  svc.config.Decode,
		ttl:       time.Minute,
		hostTPOT:  svc.config.HostTPOT,
		hostModel: svc.config.HostModelTPOT,
		modelTPOT: svc.config.ModelTPOT,
		cache:     map[waiting.TaskKey]cachedPrediction{},
	}
	if tableTPOT == nil {
		return
	}
	svc.prefill = func(_ context.Context, _ estimateRequest, d deployment) (prefillResult, error) {
		return prefillResult{Nanoseconds: 7 * time.Millisecond, DecodeTPOT: tableTPOT[d.host]}, nil
	}
}

func decodeTestService(t *testing.T, config Config) *Service {
	t.Helper()
	st := newState()
	st.applyNodes([]availableNode{
		node(loadedHost, []string{"qwen3.8-27b:latest"}, []string{"qwen3.8-27b:latest"}),
		node("host-other", []string{"qwen3.8-27b:latest"}, []string{"qwen3.8-27b:latest"}),
	}, time.Now())
	svc, err := testService(config, testSpeeds(), newStubQuality(t, trainedModels).client(), st)
	require.NoError(t, err)
	return svc
}

func decodeRequest() estimateRequest {
	req := chatRequest(loadedHost, "host-other")
	req.Model = "qwen3.8-27b"
	return req
}

func TestEstimate_DecodeUsesCentersAndConfiguredTPOT(t *testing.T) {
	config := testConfig()
	config.HostTPOT = map[string]time.Duration{loadedHost: 10 * time.Millisecond}
	svc := decodeTestService(t, config)
	withDecode(svc, &recordingPredictor{bucket: 2}, []int{300, 600, 900}, nil)

	result, err := svc.estimate(context.Background(), decodeRequest())
	require.NoError(t, err)
	require.Contains(t, result, loadedHost)

	// Bucket 2 maps to 900 tokens; 900 x 10ms is 9s, which the 2s constant is not.
	assert.Equal(t, 9*time.Second, result[loadedHost].Stages.Decode)
}

func TestEstimate_TableTPOTWinsOverConfig(t *testing.T) {
	config := testConfig()
	config.HostTPOT = map[string]time.Duration{loadedHost: 10 * time.Millisecond}
	svc := decodeTestService(t, config)
	withDecode(svc, &recordingPredictor{bucket: 1}, []int{300, 600, 900},
		map[string]time.Duration{loadedHost: 25 * time.Millisecond})

	result, err := svc.estimate(context.Background(), decodeRequest())
	require.NoError(t, err)

	assert.Equal(t, 15*time.Second, result[loadedHost].Stages.Decode, "600 tokens x the measured 25ms")
}

func TestEstimate_FallsBackWhenPredictorFails(t *testing.T) {
	config := testConfig()
	svc := decodeTestService(t, config)
	svc.decode = &decodeEstimator{
		predictor: failingPredictor{},
		centers:   []int{300, 600, 900},
		fallback:  config.Decode,
		ttl:       time.Minute,
		cache:     map[waiting.TaskKey]cachedPrediction{},
	}

	result, err := svc.estimate(context.Background(), decodeRequest())
	require.NoError(t, err)

	assert.Equal(t, config.Decode, result[loadedHost].Stages.Decode)
}

func TestEstimate_PredictsOnceAcrossHosts(t *testing.T) {
	config := testConfig()
	svc := decodeTestService(t, config)
	predictor := &recordingPredictor{bucket: 0}
	withDecode(svc, predictor, []int{300, 600, 900}, nil)

	_, err := svc.estimate(context.Background(), decodeRequest())
	require.NoError(t, err)

	assert.Equal(t, 1, predictor.calls(), "two candidate hosts must share one prediction")
}

func TestEstimate_TableTPOTFlipsTheOrder(t *testing.T) {
	config := testConfig()
	svc := decodeTestService(t, config)
	// Equal quality, equal other stages; only the measured decode rate differs.
	withDecode(svc, &recordingPredictor{bucket: 2}, []int{300, 600, 900}, map[string]time.Duration{
		loadedHost:   50 * time.Millisecond,
		"host-other": 25 * time.Millisecond,
	})

	result, err := svc.estimate(context.Background(), decodeRequest())
	require.NoError(t, err)
	require.Contains(t, result, loadedHost)
	require.Contains(t, result, "host-other")
	require.Less(t, result["host-other"].Stages.Decode, result[loadedHost].Stages.Decode)

	// The slower host must lose the ranking even though both serve the same model.
	estimates := make(map[string]prediction.RequestEstimates, len(result))
	hosts := make([]string, 0, len(result))
	for host, entry := range result {
		estimates[host] = entry.RequestEstimates
		hosts = append(hosts, host)
	}
	ranking, err := prediction.RankRequest(context.Background(), hosts, estimates, config.Lambda)
	require.NoError(t, err)
	require.NotEmpty(t, ranking)
	assert.Equal(t, "host-other", ranking[0].HostUUID)
}

func TestWaitingReusesHostDecodePrediction(t *testing.T) {
	cfg := testConfig()
	cfg.Decode = 0
	svc := decodeTestService(t, cfg)
	predictor := &recordingPredictor{}
	withDecode(svc, predictor, []int{300}, map[string]time.Duration{loadedHost: 10 * time.Millisecond, "host-other": 20 * time.Millisecond})
	req := decodeRequest()
	req.RunID, req.ID = "run", "job"
	ctx := context.Background()
	result, err := svc.estimate(ctx, req)
	require.NoError(t, err)
	require.Equal(t, 3*time.Second, result[loadedHost].Stages.Decode)
	key := waiting.TaskKey{OriginatedFrom: "origin", Engine: req.Engine, RunID: req.RunID, ID: req.ID}
	generated := 100
	jobs := []prediction.Workload{{OriginatedFrom: key.OriginatedFrom, Engine: key.Engine, RunID: key.RunID, ID: key.ID, ScheduledOn: "host-other", Model: req.Model, State: "running"}}
	snap := &waitingSnapshot{HostUUID: "host-other", Engine: req.Engine, K: 1, Running: []waiting.RunningTask{{Key: key, Phase: "decode", GeneratedTokens: &generated}}, Queued: []waiting.TaskKey{}, decode: svc.decode, workloads: jobs}
	wait, _, err := waiting.NewWaiting(snap, snap, snap).EstimateWaiting(ctx, snap.HostUUID, req.Engine, jobs)
	require.NoError(t, err)
	require.Equal(t, 4*time.Second, wait)
	full, err := snap.LookupFullDecode(ctx, key, snap.HostUUID)
	require.NoError(t, err)
	require.Equal(t, 6*time.Second, full)
	elapsed := 1500 * time.Millisecond
	snap.Predictions = []taskPrediction{{Key: key, DecodeElapsed: &elapsed}}
	snap.Running[0].GeneratedTokens = nil
	wait, _, err = waiting.NewWaiting(snap, snap, snap).EstimateWaiting(ctx, snap.HostUUID, req.Engine, jobs)
	require.NoError(t, err)
	require.Equal(t, 4500*time.Millisecond, wait)
	cachedKey := key
	cachedKey.OriginatedFrom = ""
	entry := svc.decode.cache[cachedKey]
	entry.storedAt = time.Now().Add(-2 * svc.decode.ttl)
	svc.decode.cache[cachedKey] = entry
	_, _, err = waiting.NewWaiting(snap, snap, snap).EstimateWaiting(ctx, snap.HostUUID, req.Engine, jobs)
	require.ErrorIs(t, err, waiting.ErrWaitingUnavailable)
	require.Equal(t, 1, predictor.calls())
}

func TestNoImplicitDecodeConstant(t *testing.T) {
	cfg, err := LoadConfig(func(string) string { return "" })
	require.NoError(t, err)
	require.Zero(t, cfg.Decode)
	svc := decodeTestService(t, cfg)
	_, err = svc.estimate(context.Background(), decodeRequest())
	require.ErrorContains(t, err, "decode length prediction unavailable")
}

func TestSplashProgressRequiresExclusiveDecode(t *testing.T) {
	zero, one, two, base, current := 0, 1, 2, 100, 139
	p := SplashProgress{
		Before:  SplashCounters{Submitted: &one, OutputTokens: &base, Decoding: &zero, Prefilling: &zero, Queued: &zero},
		Current: SplashCounters{Submitted: &two, OutputTokens: &current, Decoding: &one, Prefilling: &zero, Queued: &zero},
	}
	require.Equal(t, 39, *p.generated())
	p.Current.Decoding = &two
	require.Nil(t, p.generated())
	p.Current.Decoding = &one
	p.Current.OutputTokens = &zero
	require.Nil(t, p.generated())
	p.Current.OutputTokens = &current
	p.Before.Submitted = &zero
	require.Nil(t, p.generated())
}
