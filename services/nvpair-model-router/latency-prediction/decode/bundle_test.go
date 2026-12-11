// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode_test

import (
	"testing"

	"nvpair-latency-prediction/latency-prediction/decode"
)

func TestMetadata_LoadsExportedContract(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}
	if err := meta.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	if meta.EncoderName != "bert-base-multilingual-cased" {
		t.Fatalf("encoder = %q", meta.EncoderName)
	}
	if meta.MaxLen != decode.MaxLen {
		t.Fatalf("max_len = %d, want %d", meta.MaxLen, decode.MaxLen)
	}
	if len(meta.Centers) != 5 || meta.NBuckets != 5 {
		t.Fatalf("centers=%d nBuckets=%d, want 5 and 5", len(meta.Centers), meta.NBuckets)
	}
	if meta.Centers[0] != 300 || meta.Centers[4] != 1601 {
		t.Fatalf("centers = %v, want the exported [300 … 1601]", meta.Centers)
	}
	if meta.Tokenizer.DoLowerCase {
		t.Fatal("tokenizer contract says do_lower_case=true; the model was trained cased")
	}
	if meta.Tokenizer.MaxInputCharsPerWord != 100 {
		t.Fatalf("max_input_chars_per_word = %d, want 100",
			meta.Tokenizer.MaxInputCharsPerWord)
	}
}

func TestMetadata_ValidateRejectsInconsistentBucketLayout(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}

	broken := meta
	broken.Centers = append([]int(nil), meta.Centers[:4]...)
	if err := broken.Validate(); err == nil {
		t.Fatal("Validate accepted a 4-center metadata that declares 5 buckets")
	}
}

func TestMetadata_RejectsCasedModelWithLowercaseContract(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}

	broken := meta
	broken.Tokenizer.DoLowerCase = true
	if err := broken.Validate(); err == nil {
		t.Fatal("Validate accepted do_lower_case=true")
	}
}

func TestMetadata_RejectsWrongSpecialTokenIDs(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}

	broken := meta
	broken.Tokenizer.SpecialTokenIDs = map[string]int{
		"pad": 0, "unk": 100, "cls": 0, "sep": 102, "mask": 103,
	}
	if err := broken.Validate(); err == nil {
		t.Fatal("Validate accepted cls=0; the exported model uses 101")
	}
}

func TestMetadata_RejectsStripAccentsEnabled(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}

	enabled := true
	broken := meta
	broken.Tokenizer.StripAccents = &enabled
	if err := broken.Validate(); err == nil {
		t.Fatal("Validate accepted strip_accents=true; this tokenizer keeps accents")
	}
}

func TestMetadata_RejectsUnsupportedNormalizeForm(t *testing.T) {
	meta, err := decode.LoadMetadata("testdata/metadata.json")
	if err != nil {
		t.Fatalf("LoadMetadata: %v", err)
	}

	form := "NFD"
	broken := meta
	broken.Tokenizer.NormalizeForm = &form
	if err := broken.Validate(); err == nil {
		t.Fatal("Validate accepted normalize_form=NFD; this tokenizer does not normalise")
	}
}
