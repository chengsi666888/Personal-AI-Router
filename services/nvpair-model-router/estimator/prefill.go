// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"time"
)

// prefillResult is what the prefill service answers for one host. DecodeTPOT is
// zero when the rate table holds no measured decode speed for this bin; callers
// treat zero as "not available" rather than as an instant decode.
type prefillResult struct {
	Nanoseconds time.Duration
	DecodeTPOT  time.Duration
}

func fetchPrefill(ctx context.Context, request estimateRequest, d deployment) (prefillResult, error) {
	return prefillCall(ctx, request, d, nil)
}

func commitPrefill(ctx context.Context, r estimateRequest, d deployment, duration time.Duration) error {
	result, err := prefillCall(ctx, r, d, &duration)
	if err != nil {
		return err
	}
	// The commit reply is only an acknowledgement; a decode estimate there would
	// be meaningless because the request has already run.
	_ = result
	return nil
}

func prefillCall(ctx context.Context, request estimateRequest, d deployment, commit *time.Duration) (prefillResult, error) {
	endpoint, err := url.Parse(os.Getenv("NVPAIR_PREFILL_URL"))
	if err != nil || endpoint.Scheme != "http" || !net.ParseIP(endpoint.Hostname()).IsLoopback() {
		return prefillResult{}, fmt.Errorf("NVPAIR_PREFILL_URL requires a loopback HTTP address")
	}
	var gpu, cpu *uint32
	if d.state.gpuKnown && commit == nil {
		gpu, cpu = &d.state.gpuPercent, d.state.cpuPercent
	}
	payload, err := json.Marshal(struct {
		GPUPercent                         *uint32 `json:",omitempty"`
		CPUPercent                         *uint32 `json:",omitempty"`
		Engine, Model, HostUUID, RunID, ID string
		Preview                            bool
		ConfirmedOnly                      bool           `json:",omitempty"`
		Nanoseconds                        *time.Duration `json:",omitempty"`
		Request                            json.RawMessage
	}{gpu, cpu, request.Engine, d.served, d.host, request.RunID, request.ID, d.preview, len(d.state.workloads) > 0, commit, request.Request})
	if err != nil {
		return prefillResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint.String(), bytes.NewReader(payload))
	if err != nil {
		return prefillResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := prefillClient.Do(req)
	if err != nil {
		return prefillResult{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return prefillResult{}, fmt.Errorf("prefill HTTP %d", resp.StatusCode)
	}
	var result struct {
		Nanoseconds           *time.Duration
		DecodeTPOTNanoseconds *time.Duration
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return prefillResult{}, err
	}
	if result.Nanoseconds == nil || *result.Nanoseconds < 0 {
		return prefillResult{}, fmt.Errorf("invalid prefill duration")
	}
	out := prefillResult{Nanoseconds: *result.Nanoseconds}
	// A table without a decode column omits the field entirely; a non-positive
	// value is treated the same way so a bad row cannot make decode look instant.
	if result.DecodeTPOTNanoseconds != nil && *result.DecodeTPOTNanoseconds > 0 {
		out.DecodeTPOT = *result.DecodeTPOTNanoseconds
	}
	return out, nil
}

var prefillClient = &http.Client{Timeout: 2 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
