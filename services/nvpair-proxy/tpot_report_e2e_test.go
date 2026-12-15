// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/engines"
)

// TestProxy_ReportsTheEngineCountsToTheEstimator exercises the whole report path:
// a real proxy process reads the counters out of a streamed engine reply and
// posts them to an estimator address, exactly as it does in a deployment.
func TestProxy_ReportsTheEngineCountsToTheEstimator(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		if tc.profile.Name != "ollama" {
			t.Skip("only the Ollama dialect reports counters")
		}
		bin := proxyBinary(t)
		redirectConfigDir(t)

		// The engine answers like Ollama: a streamed reply whose final frame
		// carries the counters. Splitting it across writes keeps the parser
		// honest about frames that do not align with reads.
		engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/x-ndjson")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"model":"qwen3","response":"Hello"}`+"\n")
			_, _ = io.WriteString(w, `{"model":"qwen3","done":true,`)
			_, _ = io.WriteString(w, `"eval_count":16,"eval_duration":400000000}`+"\n")
		}))
		defer engine.Close()

		reports := make(chan tpotReport, 4)
		estimator := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/tpot" {
				var report tpotReport
				if err := json.NewDecoder(r.Body).Decode(&report); err == nil {
					reports <- report
				}
			}
			w.WriteHeader(http.StatusNoContent)
		}))
		defer estimator.Close()

		port := e2eFreePort(t)
		cmd := exec.Command(bin)
		cmd.Env = append(os.Environ(), "NVPAIR_ESTIMATES_URL="+estimator.URL)
		stdin, err := cmd.StdinPipe()
		require.NoError(t, err)
		stdout, err := cmd.StdoutPipe()
		require.NoError(t, err)
		require.NoError(t, cmd.Start())
		defer func() {
			_ = stdin.Close()
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}()

		source := make(chan e2eFrame, 256)
		go e2eReadFrames(t, stdout, source)
		frames := &e2eInbox{frames: source}

		port = e2eEnableWithRetry(t, stdin, frames, tc.profile.Name, port)
		host, enginePort := e2eSplitHostPort(t, engine.URL)
		e2eSend(t, stdin, 1, engines.AddressMethod(tc.profile.Name, "node/add-manual"), map[string]any{
			"id": "engine", "host": host, "port": enginePort,
			"addresses": []string{host}, "models": []string{tc.advertisedModel},
		})
		e2eWaitResult(t, frames, "1", 5*time.Second)

		body := strings.NewReader(`{"model":` + strconv.Quote(tc.requestedModel) + `,"stream":true}`)
		resp, err := http.Post("http://127.0.0.1:"+strconv.Itoa(port)+tc.inferencePath, "application/json", body)
		require.NoError(t, err, "inference POST")
		_, err = io.Copy(io.Discard, resp.Body)
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())
		require.Equal(t, http.StatusOK, resp.StatusCode)

		select {
		case report := <-reports:
			assert.Equal(t, "engine", report.Host, "the report names the node that served")
			assert.Equal(t, "ollama", report.Engine)
			assert.Equal(t, tc.requestedModel, report.Model)
			assert.Equal(t, 16, report.GeneratedTokens)
			assert.Equal(t, int64(400_000_000), report.DecodeNanos)
		case <-time.After(5 * time.Second):
			t.Fatal("no measurement reached the estimator")
		}

		e2eSend(t, stdin, 9, "shutdown", nil)
		e2eWaitResult(t, frames, "9", 5*time.Second)
	})
}
