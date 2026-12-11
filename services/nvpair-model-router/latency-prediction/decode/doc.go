// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package decode turns a prompt into a decode-length estimate for one node.
//
// The path is: Tokenizer reproduces the exported model's WordPiece behaviour,
// a Predictor (an ONNX adapter in production) maps a prompt to a length bucket,
// Metadata supplies the exported bucket centers and validates the tokenizer
// contract, and a Provider stores the resulting token count per (workload, node)
// so Waiting can read a decode duration from it.
//
// MockProvider remains for tests that need a fixed Waiting provider without a
// model.
package decode
