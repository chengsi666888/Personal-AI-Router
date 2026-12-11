// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package onnxrt

import "errors"

// ErrClosed reports a prediction attempted after Close.
var ErrClosed = errors.New("onnxrt: classifier is closed")

// ErrBuildTagMissing reports that the binary was built without the onnxrt tag.
var ErrBuildTagMissing = errors.New(
	"onnxrt: built without the 'onnxrt' build tag; rebuild with -tags onnxrt " +
		"and provide the ONNX Runtime SDK (see sdk.mk.md)")

// Config locates everything the classifier needs. Every path is explicit: a
// missing library must surface as a configuration error naming the path, not as
// a lookup that silently finds nothing.
type Config struct {
	ModelPath      string // exported decode_len.onnx
	VocabularyPath string // the vocab.txt the model was exported with
	LibraryPath    string // libonnxruntime shared library
	// NBuckets is the logits width the exported head produces. Zero derives it
	// from the first run, which is valid but lets a mismatched model through
	// until the first request; callers that already know the metadata should
	// pass it so NewClassifier can reject the mismatch at startup.
	NBuckets int
}
