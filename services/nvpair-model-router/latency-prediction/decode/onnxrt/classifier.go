// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt

import (
	"context"
	"fmt"
	"os"
	"sync"

	ort "github.com/yalue/onnxruntime_go"

	"nvpair-latency-prediction/latency-prediction/decode"
)

// Enabled reports whether this build includes the ONNX classifier.
const Enabled = true

// tensor names must match the exported graph.
const (
	inputIDsName  = "input_ids"
	attentionName = "attention_mask"
	logitsName    = "logits"
)

// environment is process-global in ONNX Runtime, so it is initialised once. A
// failed first initialisation is terminal for the process: the runtime keeps no
// state to retry from, so the same error is returned on every later attempt.
var (
	environmentOnce sync.Once
	environmentErr  error
)

// Classifier tokenises a prompt and runs the exported model to pick a length
// bucket. It implements decode.Predictor.
//
// One session is created at startup and shared by every request: measured, a
// session holds its own copy of the model (about 1.4 GB), and a single session
// serves concurrent Run calls correctly (8 goroutines x 10 runs agreed exactly),
// so a pool would only multiply memory. Creating a session costs ~170 ms, which
// is why it must not happen per request.
type Classifier struct {
	modelPath string
	tokenizer *decode.Tokenizer
	nBuckets  int

	// mu guards closed and the in-flight counter's admission, so Close cannot
	// destroy the session while a Run is using it.
	mu       sync.Mutex
	closed   bool
	inflight sync.WaitGroup

	session   *ort.DynamicAdvancedSession
	closeOnce sync.Once
	closeErr  error
}

var _ decode.Predictor = (*Classifier)(nil)

// NewClassifier validates the paths, initialises ONNX Runtime, loads the
// vocabulary, creates the session, and runs one warm-up inference. Failing here
// means the artifacts are unusable, which is a startup error rather than a
// surprise on the first routed request; it also keeps the first request from
// paying the ~170 ms session cost.
func NewClassifier(cfg Config) (*Classifier, error) {
	if cfg.ModelPath == "" || cfg.VocabularyPath == "" || cfg.LibraryPath == "" {
		return nil, fmt.Errorf("onnxrt: model, vocabulary and library paths are all required (got %+v)", cfg)
	}
	if _, err := os.Stat(cfg.LibraryPath); err != nil {
		return nil, fmt.Errorf("onnxrt: onnxruntime library %q: %w", cfg.LibraryPath, err)
	}
	if _, err := os.Stat(cfg.ModelPath); err != nil {
		return nil, fmt.Errorf("onnxrt: model %q: %w", cfg.ModelPath, err)
	}

	tokenizer, err := decode.NewTokenizer(cfg.VocabularyPath)
	if err != nil {
		return nil, fmt.Errorf("onnxrt: vocabulary %q: %w", cfg.VocabularyPath, err)
	}

	environmentOnce.Do(func() {
		ort.SetSharedLibraryPath(cfg.LibraryPath)
		environmentErr = ort.InitializeEnvironment()
	})
	if environmentErr != nil {
		return nil, fmt.Errorf("onnxrt: initialise onnxruntime (first use in this process is "+
			"final, so this cannot be retried): %w", environmentErr)
	}

	session, err := ort.NewDynamicAdvancedSession(cfg.ModelPath,
		[]string{inputIDsName, attentionName}, []string{logitsName}, nil)
	if err != nil {
		return nil, fmt.Errorf("onnxrt: create session for %q: %w", cfg.ModelPath, err)
	}

	classifier := &Classifier{
		modelPath: cfg.ModelPath,
		tokenizer: tokenizer,
		nBuckets:  cfg.NBuckets,
		session:   session,
	}
	// Warm up and validate: this proves the graph names, the logits width, and
	// the combined tokenizer+model path before any request depends on them.
	if err := classifier.warmUp(context.Background()); err != nil {
		session.Destroy()
		return nil, err
	}
	return classifier, nil
}

// warmUp runs one inference and checks the logits width against the configured
// bucket count, adopting it when the caller did not state one.
func (c *Classifier) warmUp(ctx context.Context) error {
	logits, err := c.run(ctx, []int32{101, 102})
	if err != nil {
		return fmt.Errorf("onnxrt: warm-up inference for %q: %w", c.modelPath, err)
	}
	if c.nBuckets == 0 {
		c.nBuckets = len(logits)
	}
	if len(logits) != c.nBuckets {
		return fmt.Errorf("onnxrt: model %q returns %d logits, want %d", c.modelPath, len(logits), c.nBuckets)
	}
	return nil
}

// PredictBucket tokenises prompt, runs the model and returns the most likely
// bucket index.
//
// Run itself is not interruptible: a cancellation that arrives after the last
// check below is observed when the request returns, not mid-inference. The
// inference is single-digit milliseconds on the target hardware, so the caller
// sees at most one inference of extra latency.
func (c *Classifier) PredictBucket(ctx context.Context, prompt string) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	ids, err := c.tokenizer.Encode(ctx, prompt)
	if err != nil {
		return 0, fmt.Errorf("encode prompt: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}

	logits, err := c.run(ctx, ids)
	if err != nil {
		return 0, err
	}

	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best, nil
}

// run executes one inference, holding the classifier open for its duration so
// Close cannot destroy the session underneath it.
func (c *Classifier) run(ctx context.Context, ids []int32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, ErrClosed
	}
	c.inflight.Add(1)
	session := c.session
	c.mu.Unlock()
	defer c.inflight.Done()

	ids64 := make([]int64, len(ids))
	mask64 := make([]int64, len(ids))
	for i, id := range ids {
		ids64[i] = int64(id)
		mask64[i] = 1
	}
	shape := ort.NewShape(1, int64(len(ids)))

	inputTensor, err := ort.NewTensor(shape, ids64)
	if err != nil {
		return nil, fmt.Errorf("input_ids tensor: %w", err)
	}
	defer inputTensor.Destroy()

	maskTensor, err := ort.NewTensor(shape, mask64)
	if err != nil {
		return nil, fmt.Errorf("attention_mask tensor: %w", err)
	}
	defer maskTensor.Destroy()

	outputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, int64(c.nBuckets)))
	if err != nil {
		return nil, fmt.Errorf("logits tensor: %w", err)
	}
	defer outputTensor.Destroy()

	// The output buffer belongs to this call's Go-backed tensor, so a concurrent
	// or later inference cannot overwrite it; reading before Destroy is enough.
	if err := session.Run([]ort.Value{inputTensor, maskTensor}, []ort.Value{outputTensor}); err != nil {
		return nil, fmt.Errorf("run model: %w", err)
	}

	logits := outputTensor.GetData()
	if len(logits) != c.nBuckets {
		return nil, fmt.Errorf("model returned %d logits, want %d", len(logits), c.nBuckets)
	}
	copied := make([]float32, len(logits))
	copy(copied, logits)
	return copied, nil
}

// Close waits for in-flight inferences and then destroys the session. It is safe
// to call concurrently with predictions, and safe to call more than once.
func (c *Classifier) Close() error {
	c.closeOnce.Do(func() {
		c.mu.Lock()
		c.closed = true
		c.mu.Unlock()

		// Every accepted run has already added itself to the counter, so waiting
		// here means no Run is inside the session when it is destroyed. Without
		// this the runtime would release the session under a live Run and the
		// process would fault in cgo.
		c.inflight.Wait()
		if c.session != nil {
			c.session.Destroy()
			c.session = nil
		}
	})
	return c.closeErr
}
