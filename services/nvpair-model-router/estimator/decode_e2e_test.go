// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package estimator

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"testing"
	"time"

	"nvpair-latency-prediction/latency-prediction/waiting"
)

// e2eResult is one prediction, written where the measurement driver can read it.
type e2eResult struct {
	Index    int     `json:"index"`
	Tokens   float64 `json:"tokens"`
	DecodeNS int64   `json:"decode_ns"`
	Prompt   string  `json:"prompt"`
}

// TestDecodeE2E_AgainstEngine runs the real estimator path over a prompt file and
// writes its predictions, so an external driver can compare them with an engine's
// measured decode time.
//
// It is opt-in: without E2E_DECODE_PROMPTS it skips, so CI never needs a model.
//
//	E2E_DECODE_PROMPTS  JSONL of {"prompt": "..."} (one per line)
//	E2E_DECODE_OUT      where to write {"index","tokens","decode_ns","prompt"}
//	E2E_DECODE_TPOT_MS  per-token milliseconds, standing in for the calibration table
//	DECODE_ONNX_MODEL / DECODE_ONNX_VOCAB / ONNXRUNTIME_LIB  the artifacts
func TestDecodeE2E_AgainstEngine(t *testing.T) {
	promptsPath := os.Getenv("E2E_DECODE_PROMPTS")
	if promptsPath == "" {
		t.Skip("set E2E_DECODE_PROMPTS to run the engine comparison")
	}
	outPath := os.Getenv("E2E_DECODE_OUT")
	if outPath == "" {
		t.Fatal("E2E_DECODE_OUT is required with E2E_DECODE_PROMPTS")
	}

	var tpot time.Duration
	if raw := os.Getenv("E2E_DECODE_TPOT_MS"); raw != "" {
		value, err := time.ParseDuration(raw + "ms")
		if err != nil {
			t.Fatalf("E2E_DECODE_TPOT_MS=%q: %v", raw, err)
		}
		tpot = value
	}

	estimator := newDecodeEstimator(Config{
		DecodeModel:    os.Getenv("DECODE_ONNX_MODEL"),
		DecodeVocab:    os.Getenv("DECODE_ONNX_VOCAB"),
		DecodeLibrary:  os.Getenv("ONNXRUNTIME_LIB"),
		DecodeMetadata: os.Getenv("DECODE_ONNX_METADATA"),
		Decode:         2 * time.Second,
		DecodeTTL:      time.Minute,
		ModelTPOT:      map[string]time.Duration{"qwen3.6:35b-a3b-q4_K_M": tpot},
	})
	if !estimator.enabled() {
		t.Fatalf("decode estimator is disabled; check the artifact paths")
	}

	source, err := os.Open(promptsPath)
	if err != nil {
		t.Fatalf("open prompts: %v", err)
	}
	defer source.Close()
	output, err := os.Create(outPath)
	if err != nil {
		t.Fatalf("create output: %v", err)
	}
	defer output.Close()

	encoder := json.NewEncoder(output)
	scanner := bufio.NewScanner(source)
	scanner.Buffer(make([]byte, 4<<20), 4<<20)
	index := 0
	for scanner.Scan() {
		if len(scanner.Bytes()) == 0 {
			continue
		}
		var row struct {
			Prompt string `json:"prompt"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			t.Fatalf("prompt %d: %v", index, err)
		}
		body, err := json.Marshal(map[string]string{"prompt": row.Prompt})
		if err != nil {
			t.Fatalf("prompt %d: %v", index, err)
		}
		key := waiting.TaskKey{Engine: "ollama", RunID: "e2e", ID: string(rune('a' + index))}
		tokens, ok := estimator.tokens(context.Background(), body, key)
		if !ok {
			t.Fatalf("prompt %d: no prediction", index)
		}
		decode := estimator.duration("node-a", "qwen3.6:35b-a3b-q4_K_M", tokens, 0, tpot)
		if err := encoder.Encode(e2eResult{
			Index:    index,
			Tokens:   tokens,
			DecodeNS: decode.Nanoseconds(),
			Prompt:   row.Prompt,
		}); err != nil {
			t.Fatalf("prompt %d: write result: %v", index, err)
		}
		index++
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read prompts: %v", err)
	}
	t.Logf("predicted %d prompts into %s", index, outPath)
}
