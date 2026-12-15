// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// "none" in the config file must switch persistence off rather than name a file,
// exactly as the environment setting does.
func TestLoadConfig_ConfigFileNoneDisablesPersistence(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "estimator.json")
	require.NoError(t, os.WriteFile(path, []byte(`{"tpot_state_path": "none"}`), 0o600))

	config, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return path
		}
		return ""
	})

	require.NoError(t, err)
	assert.Equal(t, "none", config.TpotStatePath)

	store := newTpotStore(config)
	if err := store.persist(time.Now()); err != nil {
		t.Fatalf("persist with none: %v", err)
	}
	if _, statErr := os.Stat(filepath.Join(dir, "none")); !os.IsNotExist(statErr) {
		t.Fatal("disabling persistence still created a file")
	}
}
