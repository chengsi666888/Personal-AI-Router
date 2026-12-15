// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build !onnxrt

// Package onnxrt runs the exported decode-length model through ONNX Runtime.
//
// The real implementation needs cgo and an ONNX Runtime SDK, so it is behind the
// "onnxrt" build tag. Without the tag this stub keeps the package buildable and
// reports the missing tag, so a default build never silently lacks the
// classifier.
package onnxrt

import (
	"context"

	"nvpair-latency-prediction/latency-prediction/decode"
)

// Enabled reports whether this build includes the ONNX classifier.
const Enabled = false

// Classifier is a placeholder in builds that exclude the cgo implementation.
type Classifier struct{}

var _ decode.Predictor = (*Classifier)(nil)

// NewClassifier always fails in a build without the onnxrt tag.
func NewClassifier(Config) (*Classifier, error) {
	return nil, ErrBuildTagMissing
}

// PredictBucket always fails in a build without the onnxrt tag.
func (c *Classifier) PredictBucket(context.Context, string) (int, error) {
	return 0, ErrBuildTagMissing
}

// Close releases nothing in a build without the onnxrt tag.
func (c *Classifier) Close() error { return nil }
