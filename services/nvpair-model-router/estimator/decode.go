// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"context"
	"encoding/json"
	"log/slog"
	"math"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/decode/onnxrt"
	"nvpair-latency-prediction/latency-prediction/waiting"
)

// defaultDecodeTTL bounds how long a prediction is reused. It must outlast a
// retry storm but not a job: a stale length would outlive the request it
// describes.
const defaultDecodeTTL = 5 * time.Minute

// maxDecodeChars bounds how much text is tokenised. The model truncates at 512
// tokens anyway, and tokenising an unbounded prompt would make the request path
// depend on how much context a caller sent.
const maxDecodeChars = 8 * 1024

// decodeEstimator turns a request body into a per-host decode duration.
//
// A nil or disabled estimator is a normal state: every method stays safe and the
// caller keeps the configured constant.
type decodeEstimator struct {
	predictor decode.Predictor // nil when the model is unavailable
	centers   []int
	fallback  time.Duration
	ttl       time.Duration
	hostTPOT  map[string]time.Duration
	hostModel map[string]map[string]time.Duration
	modelTPOT map[string]time.Duration

	mu    sync.Mutex
	cache map[waiting.TaskKey]cachedPrediction

	store *tpotStore
}

type cachedPrediction struct {
	tokens   float64
	storedAt time.Time
}

// newDecodeEstimator loads the model when it is configured and this build can
// use it. It never fails the process: a broken artifact degrades routing to the
// constant, which is strictly better than losing quality scoring entirely.
func newDecodeEstimator(cfg Config) *decodeEstimator {
	estimator := &decodeEstimator{
		fallback:  cfg.Decode,
		ttl:       cfg.DecodeTTL,
		hostTPOT:  cfg.HostTPOT,
		hostModel: cfg.HostModelTPOT,
		modelTPOT: cfg.ModelTPOT,
		cache:     make(map[waiting.TaskKey]cachedPrediction),
		store:     newTpotStore(cfg),
	}
	if estimator.fallback <= 0 {
		estimator.fallback = 2 * time.Second
	}
	if estimator.ttl <= 0 {
		estimator.ttl = defaultDecodeTTL
	}
	if cfg.DecodeModel == "" {
		return estimator
	}
	if !onnxrt.Enabled {
		// A build without the adapter would warn on every start for a feature the
		// operator cannot enable; staying quiet is the honest signal.
		return estimator
	}

	metadata := cfg.DecodeMetadata
	meta, err := decode.LoadMetadata(metadata)
	if err != nil {
		slog.Warn("decode model metadata unusable; using the constant decode time",
			"metadata", metadata, "error", err)
		return estimator
	}
	if err := meta.Validate(); err != nil {
		slog.Warn("decode model metadata rejected; using the constant decode time",
			"metadata", metadata, "error", err)
		return estimator
	}
	classifier, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      cfg.DecodeModel,
		VocabularyPath: cfg.DecodeVocab,
		LibraryPath:    cfg.DecodeLibrary,
		NBuckets:       len(meta.Centers),
	})
	if err != nil {
		slog.Warn("decode model unavailable; using the constant decode time",
			"model", cfg.DecodeModel, "error", err)
		return estimator
	}
	estimator.predictor = classifier
	estimator.centers = meta.Centers
	return estimator
}

// enabled reports whether predictions will be produced.
func (d *decodeEstimator) enabled() bool {
	return d != nil && d.predictor != nil && len(d.centers) > 0
}

// tokens predicts how many tokens the request will decode. It reports false when
// no prediction is available, which the caller treats as "use the constant".
func (d *decodeEstimator) tokens(ctx context.Context, body []byte, key waiting.TaskKey) (float64, bool) {
	if !d.enabled() {
		return 0, false
	}
	if err := ctx.Err(); err != nil {
		return 0, false
	}

	d.mu.Lock()
	cached, hit := d.cache[key]
	d.mu.Unlock()
	if hit && time.Since(cached.storedAt) < d.ttl {
		return cached.tokens, true
	}

	text := decodeText(body)
	if text == "" {
		return 0, false
	}
	bucket, err := d.predictor.PredictBucket(ctx, truncate(text, maxDecodeChars))
	if err != nil || bucket < 0 || bucket >= len(d.centers) {
		slog.Debug("decode prediction unavailable", "error", err, "bucket", bucket)
		return 0, false
	}
	tokens := float64(d.centers[bucket])

	d.mu.Lock()
	d.cache[key] = cachedPrediction{tokens: tokens, storedAt: time.Now()}
	d.mu.Unlock()
	return tokens, true
}

// durationFor resolves the decode time for one host using every source the store
// knows about, and reports which one answered.
func (d *decodeEstimator) durationFor(deployment deployment, engine string, tokens float64, observed, table time.Duration) time.Duration {
	fallback := 2 * time.Second
	if d != nil && d.fallback > 0 {
		fallback = d.fallback
	}
	if d == nil || tokens <= 0 || math.IsNaN(tokens) || math.IsInf(tokens, 0) {
		return fallback
	}
	gpuBin := -1
	if deployment.state.gpuKnown {
		gpuBin = int(deployment.state.gpuPercent) / 10
		if gpuBin > 9 {
			gpuBin = 9
		}
	}
	request := lookupRequest{
		key:      sampleKey(deployment.host, engine, deployment.model),
		observed: observed,
		table:    table,
		gpuBin:   gpuBin,
		hostIdle: deployment.state.hostIdle,
		now:      time.Now(),
	}
	if d.store != nil {
		if chosen := d.store.lookup(request); chosen.value > 0 {
			return time.Duration(math.Round(tokens * float64(chosen.value)))
		}
	} else {
		// Without a store (a test constructing the estimator directly) the two
		// per-request values are still the freshest evidence available.
		for _, candidate := range []time.Duration{observed, table} {
			if candidate > 0 {
				return time.Duration(math.Round(tokens * float64(candidate)))
			}
		}
	}
	// Configuration is the last layer before the constant.
	for _, candidate := range []time.Duration{
		d.hostModel[deployment.host][deployment.model],
		d.hostTPOT[deployment.host],
		d.modelTPOT[deployment.model],
	} {
		if candidate > 0 {
			return time.Duration(math.Round(tokens * float64(candidate)))
		}
	}
	return fallback
}

// duration resolves the decode time without a deployment. It is what the
// end-to-end test uses; production always goes through durationFor.
func (d *decodeEstimator) duration(host, model string, tokens float64, observed, table time.Duration) time.Duration {
	return d.durationFor(deployment{host: host, model: model, state: hostView{hostIdle: true}},
		"ollama", tokens, observed, table)
}

// decodeText extracts the text whose length determines the answer.
//
// For a chat request that is the system prompt plus the newest user message: the
// instruction lives there, and older turns mostly consume the 512-token window
// without changing the answer's length. A generate request uses its prompt.
func decodeText(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	var request struct {
		Prompt   string `json:"prompt"`
		System   string `json:"system"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &request); err != nil {
		return ""
	}
	if len(request.Messages) > 0 {
		var builder strings.Builder
		if request.System != "" {
			builder.WriteString(request.System)
			builder.WriteString("\n")
		}
		for i := len(request.Messages) - 1; i >= 0; i-- {
			if !strings.EqualFold(request.Messages[i].Role, "user") {
				continue
			}
			builder.WriteString(contentText(request.Messages[i].Content))
			break
		}
		return strings.TrimSpace(builder.String())
	}
	if request.Prompt != "" {
		if request.System != "" {
			return strings.TrimSpace(request.System + "\n" + request.Prompt)
		}
		return request.Prompt
	}
	return ""
}

// truncate cuts text to at most limit bytes without splitting a UTF-8 rune, so a
// multi-byte character never becomes an invalid tail.
func truncate(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(text[cut]) {
		cut--
	}
	return text[:cut]
}

// configuredTpot returns the configured per-token time for a key and the layer it
// came from, or zero when only the constant is left. /status uses it to show what
// a request would use when no measurement exists.
func (d *decodeEstimator) configuredTpot(key tpotKey) (time.Duration, string) {
	if d == nil {
		return 0, tpotSourceFallback
	}
	if value := d.hostModel[key.host][key.model]; value > 0 {
		return value, tpotSourceConfig
	}
	if value := d.hostTPOT[key.host]; value > 0 {
		return value, tpotSourceConfig
	}
	if value := d.modelTPOT[key.model]; value > 0 {
		return value, tpotSourceConfig
	}
	if d.fallback > 0 {
		return d.fallback, tpotSourceFallback
	}
	return 0, tpotSourceFallback
}
