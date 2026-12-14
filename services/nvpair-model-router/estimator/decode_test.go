// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"nvpair-latency-prediction/latency-prediction/waiting"
)

// recordingPredictor always answers with one bucket and remembers what it saw.
type recordingPredictor struct {
	mu      sync.Mutex
	bucket  int
	prompts []string
}

func (p *recordingPredictor) PredictBucket(_ context.Context, prompt string) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.prompts = append(p.prompts, prompt)
	return p.bucket, nil
}

func (p *recordingPredictor) calls() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.prompts)
}

func decodeKey(id string) waiting.TaskKey {
	return waiting.TaskKey{Engine: "ollama", RunID: "run-1", ID: id}
}

func predictive(centers []int, predictor *recordingPredictor) *decodeEstimator {
	return &decodeEstimator{
		predictor: predictor,
		centers:   centers,
		fallback:  2 * time.Second,
		ttl:       time.Minute,
		hostTPOT:  map[string]time.Duration{"host-a": 10 * time.Millisecond},
		hostModel: map[string]map[string]time.Duration{"host-a": {"m": 20 * time.Millisecond}},
		modelTPOT: map[string]time.Duration{"m": 30 * time.Millisecond},
		cache:     map[waiting.TaskKey]cachedPrediction{},
	}
}

func TestDecodeEstimator_NilAndDisabledFallBack(t *testing.T) {
	var nilEstimator *decodeEstimator
	if nilEstimator.enabled() {
		t.Fatal("nil estimator reported enabled")
	}
	if got := nilEstimator.duration("host-a", "m", 100, 0, 0); got != 0 {
		t.Fatalf("nil duration = %v, want unavailable", got)
	}
	if _, ok := nilEstimator.tokens(context.Background(), []byte(`{"prompt":"x"}`), decodeKey("1")); ok {
		t.Fatal("nil estimator produced a prediction")
	}

	disabled := &decodeEstimator{fallback: 3 * time.Second, centers: []int{10}}
	if disabled.enabled() {
		t.Fatal("estimator without a predictor reported enabled")
	}
	if got := disabled.duration("host-a", "m", 100, 0, 0); got != 3*time.Second {
		t.Fatalf("disabled duration = %v, want the configured 3s", got)
	}
}

func TestDecodeEstimator_DurationPriority(t *testing.T) {
	d := predictive([]int{300, 600}, &recordingPredictor{bucket: 0})
	tokens := 100.0

	// observed beats everything
	if got, want := d.duration("host-a", "m", tokens, 5*time.Millisecond, 6*time.Millisecond), 500*time.Millisecond; got != want {
		t.Fatalf("observed: got %v want %v", got, want)
	}
	// table beats the configured levels
	if got, want := d.duration("host-a", "m", tokens, 0, 6*time.Millisecond), 600*time.Millisecond; got != want {
		t.Fatalf("table: got %v want %v", got, want)
	}
	// host+model beats host and model
	if got, want := d.duration("host-a", "m", tokens, 0, 0), 2*time.Second; got != want {
		t.Fatalf("host+model: got %v want %v", got, want)
	}
	// host level applies to an unknown model
	if got, want := d.duration("host-a", "other", tokens, 0, 0), time.Second; got != want {
		t.Fatalf("host: got %v want %v", got, want)
	}
	// model level applies to an unknown host
	if got, want := d.duration("host-z", "m", tokens, 0, 0), 3*time.Second; got != want {
		t.Fatalf("model: got %v want %v", got, want)
	}
	// nothing matches
	if got, want := d.duration("host-z", "other", tokens, 0, 0), 2*time.Second; got != want {
		t.Fatalf("fallback: got %v want %v", got, want)
	}
}

func TestDecodeEstimator_PredictsOncePerKey(t *testing.T) {
	predictor := &recordingPredictor{bucket: 1}
	d := predictive([]int{300, 600}, predictor)
	key := decodeKey("42")

	first, ok := d.tokens(context.Background(), []byte(`{"prompt":"hello"}`), key)
	if !ok || first != 600 {
		t.Fatalf("first prediction = %v, %v; want 600, true", first, ok)
	}
	second, ok := d.tokens(context.Background(), []byte(`{"prompt":"hello"}`), key)
	if !ok || second != 600 {
		t.Fatalf("second prediction = %v, %v; want the cached 600", second, ok)
	}
	if got := predictor.calls(); got != 1 {
		t.Fatalf("predictor calls = %d, want 1", got)
	}
}

func TestDecodeEstimator_KeyIncludesEngine(t *testing.T) {
	predictor := &recordingPredictor{bucket: 0}
	d := predictive([]int{300, 600}, predictor)

	if _, ok := d.tokens(context.Background(), []byte(`{"prompt":"a"}`), decodeKey("7")); !ok {
		t.Fatal("no prediction for the first engine")
	}
	other := decodeKey("7")
	other.Engine = "mlx"
	if _, ok := d.tokens(context.Background(), []byte(`{"prompt":"a"}`), other); !ok {
		t.Fatal("no prediction for the second engine")
	}
	if got := predictor.calls(); got != 2 {
		t.Fatalf("predictor calls = %d, want 2: the same id on two engines must not share a cache entry", got)
	}
}

func TestDecodeEstimator_TruncatesBeforeTokenizing(t *testing.T) {
	predictor := &recordingPredictor{bucket: 0}
	d := predictive([]int{300, 600}, predictor)
	body := []byte(`{"prompt":"` + strings.Repeat("a", maxDecodeChars*2) + `"}`)

	if _, ok := d.tokens(context.Background(), body, decodeKey("9")); !ok {
		t.Fatal("no prediction for a long prompt")
	}
	predictor.mu.Lock()
	seen := predictor.prompts[0]
	predictor.mu.Unlock()
	if len(seen) > maxDecodeChars {
		t.Fatalf("predictor saw %d bytes, want at most %d", len(seen), maxDecodeChars)
	}
}

func TestDecodeEstimator_RejectsUnknownBucket(t *testing.T) {
	d := predictive([]int{300, 600}, &recordingPredictor{bucket: 7})

	if _, ok := d.tokens(context.Background(), []byte(`{"prompt":"a"}`), decodeKey("1")); ok {
		t.Fatal("accepted a bucket outside the metadata centers")
	}
}

func TestDecodeEstimator_MissingModelIsNotFatal(t *testing.T) {
	d := newDecodeEstimator(Config{
		DecodeModel:    "/nonexistent/decode_len.onnx",
		DecodeMetadata: "/nonexistent/metadata.json",
		Decode:         2 * time.Second,
	})
	if d == nil {
		t.Fatal("newDecodeEstimator returned nil")
	}
	if d.enabled() {
		t.Fatal("estimator reported enabled without usable artifacts")
	}
	if got := d.duration("host-a", "m", 100, 0, 0); got != 2*time.Second {
		t.Fatalf("duration = %v, want the 2s fallback", got)
	}
}

func TestDecodeText_UsesSystemAndNewestUserMessage(t *testing.T) {
	body := []byte(`{
		"system":"be brief",
		"messages":[
			{"role":"user","content":"old question"},
			{"role":"assistant","content":"old answer"},
			{"role":"user","content":[{"type":"text","text":"new question"}]}
		]}`)

	got := decodeText(body)

	if !strings.Contains(got, "be brief") || !strings.Contains(got, "new question") {
		t.Fatalf("decodeText = %q, want the system prompt and the newest user message", got)
	}
	if strings.Contains(got, "old question") {
		t.Fatalf("decodeText kept an older turn: %q", got)
	}
}

func TestDecodeText_FallsBackToPrompt(t *testing.T) {
	if got := decodeText([]byte(`{"prompt":"solo"}`)); got != "solo" {
		t.Fatalf("decodeText = %q, want solo", got)
	}
	if got := decodeText([]byte(`{"messages":[]}`)); got != "" {
		t.Fatalf("decodeText = %q, want empty", got)
	}
	if got := decodeText([]byte(`not json`)); got != "" {
		t.Fatalf("decodeText = %q, want empty for a non-JSON body", got)
	}
}

func TestDecodeRespectsGenerationLimit(t *testing.T) {
	for _, body := range []string{
		`{"prompt":"q","max_tokens":128}`,
		`{"prompt":"q","max_completion_tokens":128}`,
		`{"prompt":"q","options":{"num_predict":128}}`,
	} {
		d := predictive([]int{597}, &recordingPredictor{})
		got, ok := d.tokens(context.Background(), []byte(body), decodeKey("limit"))
		if !ok || got != 128 {
			t.Fatalf("got %v for %s", got, body)
		}
	}
}
