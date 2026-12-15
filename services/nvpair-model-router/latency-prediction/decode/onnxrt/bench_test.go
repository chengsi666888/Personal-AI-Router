// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"context"
	"sync"
	"testing"

	ort "github.com/yalue/onnxruntime_go"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/decode/onnxrt"
)

var (
	benchInitOnce sync.Once
	benchInitErr  error
)

// ensureEnvironment initialises ONNX Runtime once per test binary through the
// package's own constructor, because the environment is process-global.
func ensureEnvironment(tb testing.TB, model, vocab, lib string) {
	tb.Helper()
	benchInitOnce.Do(func() {
		classifier, err := onnxrt.NewClassifier(onnxrt.Config{
			ModelPath: model, VocabularyPath: vocab, LibraryPath: lib,
		})
		if err != nil {
			benchInitErr = err
			return
		}
		classifier.Close()
	})
	if benchInitErr != nil {
		tb.Fatalf("initialise onnxruntime: %v", benchInitErr)
	}
}

func benchInputs(tb testing.TB, vocab string) ([]int64, []int64, ort.Shape) {
	tb.Helper()
	tokenizer, err := decode.NewTokenizer(vocab)
	if err != nil {
		tb.Fatalf("NewTokenizer: %v", err)
	}
	ids, err := tokenizer.Encode(context.Background(),
		"Explain the difference between a process and a thread in one paragraph.")
	if err != nil {
		tb.Fatalf("Encode: %v", err)
	}
	ids64 := make([]int64, len(ids))
	mask64 := make([]int64, len(ids))
	for i, id := range ids {
		ids64[i] = int64(id)
		mask64[i] = 1
	}
	return ids64, mask64, ort.NewShape(1, int64(len(ids)))
}

// BenchmarkClassifier_PredictBucket measures the whole per-request path, which
// is what the routing budget cares about.
func BenchmarkClassifier_PredictBucket(b *testing.B) {
	model, vocab, lib := requireSDK(b)
	classifier, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath: model, VocabularyPath: vocab, LibraryPath: lib, NBuckets: 5,
	})
	if err != nil {
		b.Fatalf("NewClassifier: %v", err)
	}
	defer classifier.Close()

	ctx := context.Background()
	prompt := "Explain the difference between a process and a thread in one paragraph."
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := classifier.PredictBucket(ctx, prompt); err != nil {
			b.Fatalf("PredictBucket: %v", err)
		}
	}
}

// BenchmarkDynamicSessionLifecycle measures "create a session, run it, destroy
// it" so the pool decision is made on numbers.
func BenchmarkDynamicSessionLifecycle(b *testing.B) {
	model, vocab, lib := requireSDK(b)
	ort.SetSharedLibraryPath(lib)
	ensureEnvironment(b, model, vocab, lib)
	ids64, mask64, shape := benchInputs(b, vocab)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		runOnce(b, model, shape, ids64, mask64)
	}
}

// BenchmarkDynamicSessionReused measures the same work with one session, which
// is what a pool would give the request path.
func BenchmarkDynamicSessionReused(b *testing.B) {
	model, vocab, lib := requireSDK(b)
	ort.SetSharedLibraryPath(lib)
	ensureEnvironment(b, model, vocab, lib)
	ids64, mask64, shape := benchInputs(b, vocab)

	session, err := ort.NewDynamicAdvancedSession(model,
		[]string{"input_ids", "attention_mask"}, []string{"logits"}, nil)
	if err != nil {
		b.Fatalf("NewDynamicAdvancedSession: %v", err)
	}
	defer session.Destroy()

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		input, err := ort.NewTensor(shape, ids64)
		if err != nil {
			b.Fatalf("input tensor: %v", err)
		}
		mask, err := ort.NewTensor(shape, mask64)
		if err != nil {
			b.Fatalf("mask tensor: %v", err)
		}
		out, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 5))
		if err != nil {
			b.Fatalf("logits tensor: %v", err)
		}
		if err := session.Run([]ort.Value{input, mask}, []ort.Value{out}); err != nil {
			b.Fatalf("run: %v", err)
		}
		input.Destroy()
		mask.Destroy()
		out.Destroy()
	}
}

func runOnce(b *testing.B, model string, shape ort.Shape, ids64, mask64 []int64) {
	b.Helper()
	input, err := ort.NewTensor(shape, ids64)
	if err != nil {
		b.Fatalf("input tensor: %v", err)
	}
	defer input.Destroy()
	mask, err := ort.NewTensor(shape, mask64)
	if err != nil {
		b.Fatalf("mask tensor: %v", err)
	}
	defer mask.Destroy()
	out, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 5))
	if err != nil {
		b.Fatalf("logits tensor: %v", err)
	}
	defer out.Destroy()

	session, err := ort.NewAdvancedSession(model,
		[]string{"input_ids", "attention_mask"}, []string{"logits"},
		[]ort.Value{input, mask}, []ort.Value{out}, nil)
	if err != nil {
		b.Fatalf("NewAdvancedSession: %v", err)
	}
	defer session.Destroy()
	if err := session.Run(); err != nil {
		b.Fatalf("run: %v", err)
	}
}
