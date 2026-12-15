// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"context"
	"strings"
	"sync"
	"testing"
)

// One session serves every request, so concurrent predictions must agree with
// the single-threaded answer. If a future binding version broke that, this is
// where it surfaces.
func TestClassifier_ConcurrentPredictionsAgree(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx := context.Background()
	prompts := []string{
		"",
		"你好，世界。这是一个中文测试。",
		strings.Repeat("word ", 600),
	}

	want := make([]int, len(prompts))
	for i, prompt := range prompts {
		bucket, err := classifier.PredictBucket(ctx, prompt)
		if err != nil {
			t.Fatalf("baseline PredictBucket(%q): %v", prompt, err)
		}
		want[i] = bucket
	}

	const goroutines = 8
	const rounds = 3
	var wg sync.WaitGroup
	mismatches := make(chan int, goroutines*rounds*len(prompts))
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := 0; r < rounds; r++ {
				for i, prompt := range prompts {
					got, err := classifier.PredictBucket(ctx, prompt)
					if err != nil {
						t.Errorf("concurrent PredictBucket: %v", err)
						return
					}
					if got != want[i] {
						mismatches <- i
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(mismatches)
	for i := range mismatches {
		t.Fatalf("bucket disagreed under concurrency for prompt %d", i)
	}
}
