// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode

import (
	"encoding/json"
	"fmt"
	"os"
)

// Metadata mirrors the exported metadata.json: the bucket layout plus the
// tokenizer behaviour the Go port must reproduce.
type Metadata struct {
	EncoderName string            `json:"encoder_name"`
	Boundaries  []int             `json:"boundaries"`
	Centers     []int             `json:"centers"`
	MaxLen      int               `json:"max_len"`
	NBuckets    int               `json:"n_buckets"`
	Tokenizer   TokenizerContract `json:"tokenizer"`
}

// TokenizerContract is the part of the tokenizer a word list cannot express.
type TokenizerContract struct {
	Class                string         `json:"class"`
	DoLowerCase          bool           `json:"do_lower_case"`
	StripAccents         *bool          `json:"strip_accents"`
	NormalizeForm        *string        `json:"normalize_form"`
	TokenizeChineseChars bool           `json:"tokenize_chinese_chars"`
	MaxInputCharsPerWord int            `json:"max_input_chars_per_word"`
	MaxCharsSource       string         `json:"max_input_chars_per_word_source"`
	NeverSplit           []string       `json:"never_split"`
	SpecialTokenIDs      map[string]int `json:"special_token_ids"`
}

// LoadMetadata reads an exported metadata.json.
func LoadMetadata(path string) (Metadata, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Metadata{}, fmt.Errorf("read metadata: %w", err)
	}
	var meta Metadata
	if err := json.Unmarshal(data, &meta); err != nil {
		return Metadata{}, fmt.Errorf("parse metadata: %w", err)
	}
	return meta, nil
}

// specialTokenIDs is the layout the exported multilingual BERT uses. A mismatch
// means the metadata describes a different tokenizer than this port implements.
var specialTokenIDs = map[string]int{
	"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103,
}

// Validate rejects metadata the provider cannot honour honestly.
func (m Metadata) Validate() error {
	if m.EncoderName == "" {
		return fmt.Errorf("metadata: encoder_name is empty")
	}
	if m.MaxLen != MaxLen {
		return fmt.Errorf("metadata: max_len is %d, this build implements %d", m.MaxLen, MaxLen)
	}
	if m.NBuckets != len(m.Centers) {
		return fmt.Errorf("metadata: n_buckets %d does not match %d centers", m.NBuckets, len(m.Centers))
	}
	if m.NBuckets != len(m.Boundaries)+1 {
		return fmt.Errorf("metadata: n_buckets %d does not match %d boundaries",
			m.NBuckets, len(m.Boundaries))
	}
	for i := 1; i < len(m.Boundaries); i++ {
		if m.Boundaries[i] <= m.Boundaries[i-1] {
			return fmt.Errorf("metadata: boundaries are not increasing at index %d", i)
		}
	}
	for i := 1; i < len(m.Centers); i++ {
		if m.Centers[i] <= m.Centers[i-1] {
			return fmt.Errorf("metadata: centers are not increasing at index %d", i)
		}
	}
	if m.Tokenizer.DoLowerCase {
		return fmt.Errorf("metadata: tokenizer says do_lower_case=true but this tokenizer is cased")
	}
	if m.Tokenizer.StripAccents != nil && *m.Tokenizer.StripAccents {
		return fmt.Errorf("metadata: tokenizer says strip_accents=true; this tokenizer keeps accents")
	}
	if m.Tokenizer.NormalizeForm != nil && *m.Tokenizer.NormalizeForm != "" {
		return fmt.Errorf("metadata: tokenizer says normalize_form=%q; this tokenizer does not normalise",
			*m.Tokenizer.NormalizeForm)
	}
	if !m.Tokenizer.TokenizeChineseChars {
		return fmt.Errorf("metadata: tokenizer says tokenize_chinese_chars=false; " +
			"the multilingual model was trained with it enabled")
	}
	if m.Tokenizer.MaxInputCharsPerWord != maxInputCharsPerWord {
		return fmt.Errorf("metadata: max_input_chars_per_word is %d, this build implements %d",
			m.Tokenizer.MaxInputCharsPerWord, maxInputCharsPerWord)
	}
	for name, want := range specialTokenIDs {
		got, ok := m.Tokenizer.SpecialTokenIDs[name]
		if !ok {
			return fmt.Errorf("metadata: special_token_ids is missing %q", name)
		}
		if got != want {
			return fmt.Errorf("metadata: special_token_ids[%q] is %d, this build uses %d", name, got, want)
		}
	}
	return nil
}
