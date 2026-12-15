// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

// MaxLen is the sequence length the exported model was trained with.
const MaxLen = 512

// maxContentTokens leaves room for the [CLS] and [SEP] frame inside MaxLen.
const maxContentTokens = MaxLen - 2

// maxInputCharsPerWord mirrors BERT's wordpiece limit: a longer word becomes
// [UNK] instead of splitting into a prefix.
const maxInputCharsPerWord = 100

// Tokenizer reproduces the exported model's WordPiece behaviour: cased input,
// Chinese characters split per character, no accent stripping.
type Tokenizer struct {
	vocab    map[string]int32
	unkID    int32
	clsID    int32
	sepID    int32
	maxChars int
}

// NewTokenizer reads a vocab.txt whose line number is the token id.
func NewTokenizer(vocabPath string) (*Tokenizer, error) {
	data, err := os.ReadFile(vocabPath)
	if err != nil {
		return nil, fmt.Errorf("read vocab: %w", err)
	}
	lines := strings.Split(string(data), "\n")
	t := &Tokenizer{vocab: make(map[string]int32, len(lines)), maxChars: maxInputCharsPerWord}
	for id, line := range lines {
		token := strings.TrimSuffix(line, "\r")
		if token == "" {
			continue
		}
		if _, ok := t.vocab[token]; !ok {
			t.vocab[token] = int32(id)
		}
	}
	if len(t.vocab) == 0 {
		return nil, errors.New("vocab is empty")
	}
	for token, target := range map[string]*int32{
		"[UNK]": &t.unkID, "[CLS]": &t.clsID, "[SEP]": &t.sepID,
	} {
		id, ok := t.vocab[token]
		if !ok {
			return nil, fmt.Errorf("vocab is missing %s", token)
		}
		*target = id
	}
	return t, nil
}

// Encode returns the token ids of text framed by [CLS] and [SEP], truncated to
// MaxLen. A single sequence needs no padding, so every id is attended.
func (t *Tokenizer) Encode(ctx context.Context, text string) ([]int32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	words := t.basicTokenize(text)
	ids := make([]int32, 0, len(words)+2)
	for _, word := range words {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ids = append(ids, t.wordpiece(word)...)
	}
	if len(ids) > maxContentTokens {
		ids = ids[:maxContentTokens]
	}
	out := make([]int32, 0, len(ids)+2)
	out = append(out, t.clsID)
	out = append(out, ids...)
	out = append(out, t.sepID)
	return out, nil
}

// basicTokenize cleans the text, isolates CJK characters, splits on space, then
// splits each word around punctuation.
func (t *Tokenizer) basicTokenize(text string) []string {
	cleaned := cleanText(text)
	spaced := splitChineseChars(cleaned)
	words := strings.Fields(spaced)
	out := make([]string, 0, len(words))
	for _, word := range words {
		out = append(out, splitOnPunc(word)...)
	}
	return out
}

// splitOnPunc turns every punctuation character into its own word, matching
// BERT's BasicTokenizer: a run of non-punctuation stays together.
func splitOnPunc(word string) []string {
	runes := []rune(word)
	out := make([]string, 0, len(runes))
	start := -1
	for i, r := range runes {
		if isPunctuation(r) {
			if start >= 0 {
				out = append(out, string(runes[start:i]))
				start = -1
			}
			out = append(out, string(r))
			continue
		}
		if start < 0 {
			start = i
		}
	}
	if start >= 0 {
		out = append(out, string(runes[start:]))
	}
	return out
}

// isPunctuation follows transformers' rule: the ASCII punctuation ranges, or a
// Unicode category starting with "P" (which covers 、。 and other CJK marks).
func isPunctuation(r rune) bool {
	if (r >= 33 && r <= 47) || (r >= 58 && r <= 64) || (r >= 91 && r <= 96) || (r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}

// cleanText drops the replacement character and control characters, and folds
// every whitespace run to a single space.
func cleanText(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		switch {
		case r == 0 || r == utf8.RuneError:
			continue
		case isControl(r):
			continue
		case isWhitespace(r):
			b.WriteRune(' ')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func isControl(r rune) bool {
	if r == '\t' || r == '\n' || r == '\r' {
		return false
	}
	return unicode.Is(unicode.Cc, r) || unicode.Is(unicode.Cf, r) ||
		unicode.Is(unicode.Co, r) || unicode.Is(unicode.Cs, r)
}

func isWhitespace(r rune) bool {
	if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
		return true
	}
	return unicode.Is(unicode.Zs, r)
}

// splitChineseChars puts a space on both sides of every CJK ideograph so the
// following split treats each character as its own word.
func splitChineseChars(text string) string {
	var b strings.Builder
	b.Grow(len(text) * 2)
	for _, r := range text {
		if isChineseChar(r) {
			b.WriteRune(' ')
			b.WriteRune(r)
			b.WriteRune(' ')
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func isChineseChar(r rune) bool {
	switch {
	case r >= 0x4E00 && r <= 0x9FFF,
		r >= 0x3400 && r <= 0x4DBF,
		r >= 0x20000 && r <= 0x2A6DF,
		r >= 0x2A700 && r <= 0x2B73F,
		r >= 0x2B740 && r <= 0x2B81F,
		r >= 0x2B820 && r <= 0x2CEAF,
		r >= 0xF900 && r <= 0xFAFF,
		r >= 0x2F800 && r <= 0x2FA1F:
		return true
	}
	return false
}

// wordpiece applies greedy longest-match-first, requiring the "##" prefix on
// every piece after the first.
func (t *Tokenizer) wordpiece(word string) []int32 {
	runes := []rune(word)
	if len(runes) > t.maxChars {
		return []int32{t.unkID}
	}
	pieces := make([]int32, 0, len(runes))
	start := 0
	for start < len(runes) {
		end := len(runes)
		var found int32
		matched := false
		for end > start {
			candidate := string(runes[start:end])
			if start > 0 {
				candidate = "##" + candidate
			}
			if id, ok := t.vocab[candidate]; ok {
				found, matched = id, true
				break
			}
			end--
		}
		if !matched {
			return []int32{t.unkID}
		}
		pieces = append(pieces, found)
		start = end
	}
	return pieces
}
