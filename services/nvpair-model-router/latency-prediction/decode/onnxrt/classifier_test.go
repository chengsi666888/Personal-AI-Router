// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/decode/onnxrt"
)

// The adapter tests need real artifacts, so they are opt-in: a plain `go test
// -tags onnxrt` on a machine without the export must not report success having
// asserted nothing.
func requireSDK(t testing.TB) (modelPath, vocabPath, libPath string) {
	t.Helper()
	if os.Getenv("ONNXRT_TEST_SDK") != "1" {
		t.Skip("set ONNXRT_TEST_SDK=1 (plus DECODE_ONNX_MODEL, DECODE_ONNX_VOCAB, ONNXRUNTIME_LIB) to run the ONNX adapter tests")
	}
	modelPath = os.Getenv("DECODE_ONNX_MODEL")
	vocabPath = os.Getenv("DECODE_ONNX_VOCAB")
	libPath = os.Getenv("ONNXRUNTIME_LIB")
	for name, path := range map[string]string{
		"DECODE_ONNX_MODEL": modelPath,
		"DECODE_ONNX_VOCAB": vocabPath,
		"ONNXRUNTIME_LIB":   libPath,
	} {
		if path == "" {
			t.Fatalf("%s is required when ONNXRT_TEST_SDK=1", name)
		}
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("%s=%q: %v", name, path, err)
		}
	}
	return modelPath, vocabPath, libPath
}

func newTestClassifier(t *testing.T) *onnxrt.Classifier {
	t.Helper()
	modelPath, vocabPath, libPath := requireSDK(t)
	classifier, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      modelPath,
		VocabularyPath: vocabPath,
		LibraryPath:    libPath,
		NBuckets:       5,
	})
	if err != nil {
		t.Fatalf("NewClassifier: %v", err)
	}
	return classifier
}

func TestClassifier_PredictsKnownBuckets(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	// Reference buckets from the Python side for the same export.
	cases := []struct {
		prompt string
		bucket int
	}{
		{"", 0},
		{"你好，世界。这是一个中文测试。", 0},
	}
	for _, tc := range cases {
		got, err := classifier.PredictBucket(context.Background(), tc.prompt)
		if err != nil {
			t.Fatalf("PredictBucket(%q): %v", tc.prompt, err)
		}
		if got != tc.bucket {
			t.Fatalf("prompt %q: bucket %d, want %d", tc.prompt, got, tc.bucket)
		}
	}

	// A prompt long enough to be truncated must still predict; its exact bucket
	// is pinned by the parity test, not guessed here.
	if _, err := classifier.PredictBucket(context.Background(), strings.Repeat("word ", 4000)); err != nil {
		t.Fatalf("long prompt: %v", err)
	}
}

func TestClassifier_ReportsMissingLibrary(t *testing.T) {
	_, vocabPath, _ := requireSDK(t)
	_, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      os.Getenv("DECODE_ONNX_MODEL"),
		VocabularyPath: vocabPath,
		LibraryPath:    "/nonexistent/libonnxruntime.dylib",
	})
	if err == nil {
		t.Fatal("NewClassifier accepted a missing library")
	}
	if !strings.Contains(strings.ToLower(err.Error()), "onnxruntime") {
		t.Fatalf("error does not name onnxruntime: %v", err)
	}
}

func TestClassifier_ReportsMissingModel(t *testing.T) {
	_, vocabPath, libPath := requireSDK(t)
	_, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      "/nonexistent/decode_len.onnx",
		VocabularyPath: vocabPath,
		LibraryPath:    libPath,
	})
	if err == nil {
		t.Fatal("NewClassifier accepted a missing model")
	}
	if !strings.Contains(err.Error(), "decode_len.onnx") {
		t.Fatalf("error does not name the model path: %v", err)
	}
}

func TestClassifier_RejectsBucketCountMismatch(t *testing.T) {
	modelPath, vocabPath, libPath := requireSDK(t)
	_, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      modelPath,
		VocabularyPath: vocabPath,
		LibraryPath:    libPath,
		NBuckets:       4, // the exported head produces 5
	})
	if err == nil {
		t.Fatal("NewClassifier accepted a bucket count the model does not produce")
	}
	if !strings.Contains(err.Error(), "logits") {
		t.Fatalf("error does not mention logits: %v", err)
	}
}

func TestClassifier_ImplementsPredictor(t *testing.T) {
	var predictor decode.Predictor = newTestClassifier(t)
	defer predictor.(*onnxrt.Classifier).Close()

	if _, err := predictor.PredictBucket(context.Background(), "hello"); err != nil {
		t.Fatalf("PredictBucket through the interface: %v", err)
	}
}

// Close must not destroy the session underneath a running inference: doing so
// faults inside cgo rather than returning an error.
func TestClassifier_CloseIsSafeDuringPredictions(t *testing.T) {
	classifier := newTestClassifier(t)

	var wg sync.WaitGroup
	started := make(chan struct{}, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 5; j++ {
				select {
				case started <- struct{}{}:
				default:
				}
				if _, err := classifier.PredictBucket(context.Background(), "hello world"); err != nil {
					// After Close, ErrClosed is the expected outcome.
					if errors.Is(err, onnxrt.ErrClosed) {
						return
					}
					t.Errorf("PredictBucket during Close: %v", err)
					return
				}
			}
		}()
	}
	<-started
	if err := classifier.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	wg.Wait()

	if _, err := classifier.PredictBucket(context.Background(), "hello"); !errors.Is(err, onnxrt.ErrClosed) {
		t.Fatalf("PredictBucket after Close = %v, want ErrClosed", err)
	}
	if err := classifier.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestClassifier_HonoursCancellation(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := classifier.PredictBucket(ctx, "hello"); !errors.Is(err, context.Canceled) {
		t.Fatalf("PredictBucket on a canceled context = %v, want context.Canceled", err)
	}
}

func TestClassifier_HandlesLongAndEmptyPrompts(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx := context.Background()
	cases := map[string]string{
		"empty":      "",
		"whitespace": "   \t\n ",
		"truncated":  strings.Repeat("word ", 5000),
	}
	for name, prompt := range cases {
		bucket, err := classifier.PredictBucket(ctx, prompt)
		if err != nil {
			t.Fatalf("%s prompt: %v", name, err)
		}
		if bucket < 0 || bucket >= 5 {
			t.Fatalf("%s prompt: bucket %d out of range", name, bucket)
		}
	}
}
