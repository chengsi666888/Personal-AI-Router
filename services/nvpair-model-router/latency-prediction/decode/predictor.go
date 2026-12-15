// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode

import "context"

// Predictor turns a prompt into a length bucket. The ONNX adapter implements it.
//
// It lives beside the tokenizer rather than with a storage type because both the
// adapter and its consumers need only this contract: the estimator calls it once
// per request and does its own per-host bookkeeping.
type Predictor interface {
	PredictBucket(ctx context.Context, prompt string) (int, error)
}
