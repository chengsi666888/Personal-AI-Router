// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"os"
	"testing"
)

type goldenBucket struct {
	Prompt string `json:"prompt"`
	Bucket int    `json:"bucket"`
}

func loadGoldenBuckets(t *testing.T) []goldenBucket {
	t.Helper()
	file, err := os.Open("testdata/golden_buckets.jsonl.gz")
	if err != nil {
		if os.IsNotExist(err) {
			// The fixture is derived from the exported model and kept out of the
			// repository: it contains sample prompts. Regenerate it with
			// probe/gen_golden_buckets.py to run this comparison.
			t.Skip("golden bucket fixture is not present; regenerate it with probe/gen_golden_buckets.py")
		}
		t.Fatalf("open bucket fixture: %v", err)
	}
	defer file.Close()
	unzipped, err := gzip.NewReader(file)
	if err != nil {
		t.Fatalf("gunzip bucket fixture: %v", err)
	}
	defer unzipped.Close()

	var rows []goldenBucket
	scanner := bufio.NewScanner(unzipped)
	scanner.Buffer(make([]byte, 1<<20), 1<<20)
	for scanner.Scan() {
		if len(scanner.Bytes()) == 0 {
			continue
		}
		var row goldenBucket
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			t.Fatalf("decode bucket fixture row: %v", err)
		}
		rows = append(rows, row)
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan bucket fixture: %v", err)
	}
	return rows
}

// The Go classifier must reproduce the Python reference bucket for every golden
// prompt: a single disagreement would mis-route a request.
func TestClassifier_MatchesPythonBuckets(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	rows := loadGoldenBuckets(t)
	if len(rows) != 1000 {
		t.Fatalf("fixture has %d rows, want 1000", len(rows))
	}

	ctx := context.Background()
	for i, row := range rows {
		got, err := classifier.PredictBucket(ctx, row.Prompt)
		if err != nil {
			t.Fatalf("row %d: PredictBucket: %v", i, err)
		}
		if got != row.Bucket {
			t.Fatalf("row %d: prompt %q go bucket %d, python %d", i, row.Prompt, got, row.Bucket)
		}
	}
}
