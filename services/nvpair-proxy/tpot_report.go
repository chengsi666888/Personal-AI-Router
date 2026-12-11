// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/url"
	"sync"
	"sync/atomic"
	"time"
)

// tpotQueueSize bounds how many samples may wait for the estimator. Reports are
// an optimisation: when the queue is full, losing a sample costs less than
// slowing a request down.
const tpotQueueSize = 64

// tpotReportTimeout bounds one report. The estimator is local and answers with a
// status code after a map update, so anything slower is not worth waiting for.
const tpotReportTimeout = 200 * time.Millisecond

// tpotReport is one measurement sent to the estimator.
type tpotReport struct {
	Host              string `json:"host"`
	Engine            string `json:"engine"`
	Model             string `json:"model"`
	GeneratedTokens   int    `json:"generatedTokens"`
	DecodeNanos       int64  `json:"decodeNanos"`
	CreatedAtMillis   int64  `json:"createdAtMillis"`
	CompletedAtMillis int64  `json:"completedAtMillis"`
}

// tpotSender posts measured rates to the estimator without ever blocking a
// request: a bounded queue feeds one goroutine.
type tpotSender struct {
	endpoint string
	queue    chan tpotReport
	dropped  atomic.Int64
	client   *http.Client
	once     sync.Once
}

func newTpotSender(endpoint string) *tpotSender {
	sender := &tpotSender{
		endpoint: endpoint,
		queue:    make(chan tpotReport, tpotQueueSize),
		client:   &http.Client{Timeout: tpotReportTimeout},
	}
	return sender
}

// report queues one sample, dropping it when the queue is full.
func (s *tpotSender) report(sample tpotReport) {
	if s == nil || s.endpoint == "" {
		return
	}
	s.once.Do(func() { go s.run() })
	s.enqueue(sample)
}

// enqueue is the part of report that must never block, kept separate so it can
// be exercised without racing the consumer.
func (s *tpotSender) enqueue(sample tpotReport) {
	select {
	case s.queue <- sample:
	default:
		s.dropped.Add(1)
	}
}

// run delivers queued samples until the process ends.
func (s *tpotSender) run() {
	for sample := range s.queue {
		s.send(sample)
	}
}

func (s *tpotSender) send(sample tpotReport) {
	payload, err := json.Marshal(sample)
	if err != nil {
		return
	}
	target, err := tpotURL(s.endpoint)
	if err != nil {
		slog.Debug("tpot report has no usable endpoint", "error", err)
		return
	}
	request, err := http.NewRequest(http.MethodPost, target, bytes.NewReader(payload))
	if err != nil {
		return
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := s.client.Do(request)
	if err != nil {
		slog.Debug("tpot report failed", "error", err)
		return
	}
	response.Body.Close()
}

// tpotURL puts the sample path on the estimator's address, preserving whatever
// scheme and port the proxy was configured with.
func tpotURL(endpoint string) (string, error) {
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return "", err
	}
	if parsed.Scheme == "" || parsed.Host == "" {
		return "", errMissingEndpoint
	}
	parsed.Path = "/tpot"
	parsed.RawQuery = ""
	parsed.Fragment = ""
	return parsed.String(), nil
}

// errMissingEndpoint reports an estimator address that cannot carry a path.
type missingEndpointError struct{}

func (missingEndpointError) Error() string { return "estimator endpoint is not an HTTP address" }

var errMissingEndpoint = missingEndpointError{}
