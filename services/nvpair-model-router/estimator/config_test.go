// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/appdir"
)

func TestLoadConfig_UsesDefaultsWithoutEnvironmentOrConfigFile(t *testing.T) {
	config, err := LoadConfig(func(string) string { return "" })

	require.NoError(t, err)
	defaultStatePath, pathErr := appdir.Path("estimator", "tpot-state.json")
	require.NoError(t, pathErr)
	assert.Equal(t, Config{
		ListenAddress: "127.0.0.1:8261",
		QualityURL:    "http://127.0.0.1:8200",
		Lambda:        0.1,
		DefaultSlots:  1,
		Hosts:         map[string]hostConfig{},
		Models:        map[string]modelConfig{},
		DecodeTTL:     defaultDecodeTTL,

		TpotObservationTTL: 120 * time.Second,
		TpotProbeTTL:       180 * time.Second,
		TpotMax:            time.Second,
		TpotProbeInterval:  defaultProbeInterval,
		TpotProbeTokens:    16,
		TpotProbeTimeout:   10 * time.Second,
		TpotStatePath:      defaultStatePath,
		LocalEngines:       map[string]string{},
		HostTPOT:           map[string]time.Duration{},
		HostModelTPOT:      map[string]map[string]time.Duration{},
		ModelTPOT:          map[string]time.Duration{},
	}, config)
}

func TestLoadConfig_ResolvesDecodeArtifactsAgainstTheConfigDirectory(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "estimator.json")
	library := filepath.Join(t.TempDir(), "libonnxruntime.dylib")
	settings, err := json.Marshal(map[string]string{
		"decode_model":   "model/decode_len.onnx",
		"decode_library": library,
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, settings, 0o600))

	config, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return path
		}
		return ""
	})

	require.NoError(t, err)
	assert.Equal(t, filepath.Join(dir, "model", "decode_len.onnx"), config.DecodeModel)
	assert.Equal(t, filepath.Join(dir, "model", "vocab.txt"), config.DecodeVocab)
	assert.Equal(t, filepath.Join(dir, "model", "metadata.json"), config.DecodeMetadata)
	assert.Equal(t, library, config.DecodeLibrary, "absolute paths stay as written")
	assert.Equal(t, dir, config.BaseDir)
}

func TestLoadConfig_ConvertsDecodeTimesAndIgnoresUnusableOnes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "estimator.json")
	settings := `{
		"hosts": {
			"host-a": {"tpot_ms": 12.5, "model_tpot_ms": {"qwen3.6:35b": 20}},
			"host-b": {"tpot_ms": 0, "model_tpot_ms": {"qwen3.6:35b": -1}}
		},
		"models": {"qwen3.6:35b": {"weight_bytes": 1000, "tpot_ms": 30}}
	}`
	require.NoError(t, os.WriteFile(path, []byte(settings), 0o600))

	config, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return path
		}
		return ""
	})

	require.NoError(t, err, "an unusable tpot is a warning, not a startup failure")
	assert.Equal(t, 12500*time.Microsecond, config.HostTPOT["host-a"])
	assert.Equal(t, 20*time.Millisecond, config.HostModelTPOT["host-a"]["qwen3.6:35b"])
	assert.NotContains(t, config.HostTPOT, "host-b")
	assert.NotContains(t, config.HostModelTPOT, "host-b")
	assert.Equal(t, 30*time.Millisecond, config.ModelTPOT["qwen3.6:35b"])
}

func TestLoadConfig_ReadsTheEnvironmentAndTheConfigFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "estimator.json")
	settings := `{
		"lambda": 0.25,
		"decode_seconds": 1.5,
		"default_slots": 2,
		"hosts": {
			"host-a": {"model": "gemma-4-26b-a4b", "slots": 4, "load_bytes_per_second": 500000000}
		},
		"models": {
			"gemma-4-26b-a4b": {"weight_bytes": 52000000000},
			"qwen3.8-27b": {"weight_bytes": 17000000000, "load_path": "nvme"}
		}
	}`
	require.NoError(t, os.WriteFile(path, []byte(settings), 0o600))
	env := map[string]string{
		EnvListenAddress: "http://localhost:8262",
		EnvQualityURL:    "http://127.0.0.1:8300/",
		EnvConfigPath:    path,
	}

	config, err := LoadConfig(func(name string) string { return env[name] })

	require.NoError(t, err)
	assert.Equal(t, "127.0.0.1:8262", config.ListenAddress)
	assert.Equal(t, "http://127.0.0.1:8300", config.QualityURL)
	assert.Equal(t, 0.25, config.Lambda)
	assert.Equal(t, 1500*time.Millisecond, config.Decode)
	assert.Equal(t, 2, config.DefaultSlots)
	assert.Equal(t, map[string]hostConfig{
		"host-a": {Model: "gemma-4-26b-a4b", Slots: 4, LoadBytesPerSecond: 500_000_000},
	}, config.Hosts)
	assert.Equal(t, map[string]modelConfig{
		// An empty load_path means the default storage, which the estimator
		// resolves when it estimates a load.
		"gemma-4-26b-a4b": {WeightBytes: 52_000_000_000},
		"qwen3.8-27b":     {WeightBytes: 17_000_000_000, LoadPath: "nvme"},
	}, config.Models)
}

func TestLoadConfig_AcceptsOnlyAnAddressOnThisMachine(t *testing.T) {
	accept := func(name, raw, expected string) {
		t.Run(name, func(t *testing.T) {
			config, err := LoadConfig(func(name string) string {
				if name == EnvListenAddress {
					return raw
				}
				return ""
			})

			require.NoError(t, err)
			assert.Equal(t, expected, config.ListenAddress)
		})
	}
	reject := func(name, raw string) {
		t.Run(name, func(t *testing.T) {
			_, err := LoadConfig(func(name string) string {
				if name == EnvListenAddress {
					return raw
				}
				return ""
			})

			assert.ErrorContains(t, err, EnvListenAddress)
		})
	}

	accept("loopback address with a port", "http://127.0.0.1:8262", "127.0.0.1:8262")
	accept("localhost with a port", "http://localhost:8262", "127.0.0.1:8262")
	reject("every interface", "http://0.0.0.0:8261")
	reject("another machine", "http://192.168.1.5:8261")
	reject("no port", "http://127.0.0.1")
	reject("HTTPS", "https://127.0.0.1:8261")
}

func TestLoadConfig_RejectsSettingsThatWouldBreakScoring(t *testing.T) {
	reject := func(name, settings, wantMessage string) {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "estimator.json")
			require.NoError(t, os.WriteFile(path, []byte(settings), 0o600))

			_, err := LoadConfig(func(name string) string {
				if name == EnvConfigPath {
					return path
				}
				return ""
			})

			assert.ErrorContains(t, err, wantMessage)
		})
	}

	reject("negative lambda", `{"lambda": -0.5}`, "lambda")
	reject("zero decode time", `{"decode_seconds": 0}`, "decode_seconds")
	reject("no slot at all", `{"default_slots": 0}`, "default_slots")
	reject("host without a name", `{"hosts": {"": {}}}`, "empty host")
	reject("model without a weight size", `{"models": {"qwen3.8-27b": {"weight_bytes": 0}}}`, "weight_bytes")
}

func TestLoadConfig_RejectsAMisspelledConfigFileKey(t *testing.T) {
	path := filepath.Join(t.TempDir(), "estimator.json")
	// A misspelled key would silently leave lambda at its default.
	require.NoError(t, os.WriteFile(path, []byte(`{"lamba": 0.5}`), 0o600))

	_, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return path
		}
		return ""
	})

	assert.ErrorContains(t, err, EnvConfigPath)
}

func TestLoadConfig_ReportsAMissingConfigFile(t *testing.T) {
	_, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return filepath.Join(t.TempDir(), "missing.json")
		}
		return ""
	})

	assert.ErrorContains(t, err, EnvConfigPath)
}

// Probing is on by default; the environment can change the interval or turn it off.
func TestLoadConfig_ProbeIntervalDefaultsToThirtySeconds(t *testing.T) {
	config, err := LoadConfig(func(string) string { return "" })

	require.NoError(t, err)
	assert.Equal(t, 30*time.Second, config.TpotProbeInterval)
}

func TestLoadConfig_EnvironmentOverridesTheProbeInterval(t *testing.T) {
	config, err := LoadConfig(func(name string) string {
		if name == EnvProbeSeconds {
			return "45"
		}
		return ""
	})

	require.NoError(t, err)
	assert.Equal(t, 45*time.Second, config.TpotProbeInterval)
}

// Zero is the documented way to turn probing off, so it must not fall back to the
// default.
func TestLoadConfig_ZeroProbeSecondsDisablesProbing(t *testing.T) {
	config, err := LoadConfig(func(name string) string {
		if name == EnvProbeSeconds {
			return "0"
		}
		return ""
	})

	require.NoError(t, err)
	assert.Zero(t, config.TpotProbeInterval)
}

func TestLoadConfig_ConfigFileCanDisableProbing(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "estimator.json")
	require.NoError(t, os.WriteFile(path, []byte(`{"tpot_probe_seconds": 0}`), 0o600))

	config, err := LoadConfig(func(name string) string {
		if name == EnvConfigPath {
			return path
		}
		return ""
	})

	require.NoError(t, err)
	assert.Zero(t, config.TpotProbeInterval)
}
