// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode_test

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"nvpair-latency-prediction/latency-prediction/decode"
)

type goldenRow struct {
	Prompt   string  `json:"prompt"`
	InputIDs []int32 `json:"input_ids"`
}

func loadGolden(t *testing.T) []goldenRow {
	t.Helper()
	f, err := os.Open("testdata/golden_tokens.jsonl.gz")
	if err != nil {
		t.Fatalf("open golden: %v", err)
	}
	defer f.Close()
	unzipped, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gunzip golden: %v", err)
	}
	defer unzipped.Close()

	var rows []goldenRow
	scanner := bufio.NewScanner(unzipped)
	scanner.Buffer(make([]byte, 1<<20), 1<<20)
	for scanner.Scan() {
		if len(strings.TrimSpace(scanner.Text())) == 0 {
			continue
		}
		var row goldenRow
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			t.Fatalf("decode golden row: %v", err)
		}
		rows = append(rows, row)
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan golden: %v", err)
	}
	return rows
}

func TestTokenizer_MatchesGoldenFixtures(t *testing.T) {
	tokenizer, err := decode.NewTokenizer("testdata/vocab.txt")
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}

	rows := loadGolden(t)
	if len(rows) != 1000 {
		t.Fatalf("golden rows = %d, want 1000", len(rows))
	}

	for _, row := range rows {
		got, err := tokenizer.Encode(context.Background(), row.Prompt)
		if err != nil {
			t.Fatalf("Encode(%q): %v", row.Prompt, err)
		}
		if !slices.Equal(got, row.InputIDs) {
			t.Fatalf("prompt %q\n got %v\nwant %v", row.Prompt, got, row.InputIDs)
		}
	}
}

func TestTokenizer_HandlesEdgeInputs(t *testing.T) {
	tokenizer, err := decode.NewTokenizer("testdata/vocab.txt")
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}
	ctx := context.Background()

	empty, err := tokenizer.Encode(ctx, "")
	if err != nil {
		t.Fatalf("Encode(empty): %v", err)
	}
	want := []int32{101, 102}
	if !slices.Equal(empty, want) {
		t.Fatalf("empty prompt = %v, want %v", empty, want)
	}

	whitespace, err := tokenizer.Encode(ctx, "   \t\n ")
	if err != nil {
		t.Fatalf("Encode(whitespace): %v", err)
	}
	if !slices.Equal(whitespace, want) {
		t.Fatalf("whitespace prompt = %v, want %v", whitespace, want)
	}

	cjk, err := tokenizer.Encode(ctx, "你好，世界")
	if err != nil {
		t.Fatalf("Encode(cjk): %v", err)
	}
	if len(cjk) <= 3 {
		t.Fatalf("CJK prompt collapsed to %v", cjk)
	}
	for _, id := range cjk[1 : len(cjk)-1] {
		if id == 100 {
			t.Fatalf("CJK prompt produced [UNK] for %q: %v", "你好，世界", cjk)
		}
	}

	longWord, err := tokenizer.Encode(ctx, strings.Repeat("x", 150))
	if err != nil {
		t.Fatalf("Encode(long word): %v", err)
	}
	if !slices.Contains(longWord, int32(100)) {
		t.Fatalf("150-char word = %v, want an [UNK] (100)", longWord)
	}
}

func TestTokenizer_TruncatesToMaxLen(t *testing.T) {
	tokenizer, err := decode.NewTokenizer("testdata/vocab.txt")
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}

	got, err := tokenizer.Encode(context.Background(), strings.Repeat("word ", 5000))
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if len(got) != decode.MaxLen {
		t.Fatalf("len = %d, want %d", len(got), decode.MaxLen)
	}
	if got[0] != 101 || got[len(got)-1] != 102 {
		t.Fatalf("truncated sequence lost its [CLS]/[SEP] frame: first=%d last=%d", got[0], got[len(got)-1])
	}
}
