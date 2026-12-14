// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package estimator

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/url"
	"os"

	"nvpair-shared/appdir"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// The broker starts the estimator and the proxies with its own environment, so
// the first variable below configures both ends of the scoring connection.
const (
	// EnvListenAddress is the address the estimator serves on. The proxy reads
	// the same variable as the address it sends scoring requests to.
	EnvListenAddress = "NVPAIR_ESTIMATES_URL"
	// EnvQualityURL is where mf_router answers POST /v1/quality.
	EnvQualityURL = "NVPAIR_ESTIMATOR_MF_ROUTER_URL"
	// EnvRegistryPath is mf_router's models YAML, the source of prefill speed.
	EnvRegistryPath = "NVPAIR_ESTIMATOR_MODEL_REGISTRY"
	// EnvConfigPath is an optional JSON file holding the settings in configFile.
	EnvConfigPath = "NVPAIR_ESTIMATOR_CONFIG"
	// EnvNodeID names this machine so probe samples are stored under the node
	// the broker already publishes.
	EnvNodeID = "NVPAIR_NODE_ID"
	// EnvLocalEngines is a JSON object mapping engine names to loopback URLs.
	EnvLocalEngines = "NVPAIR_LOCAL_ENGINES"
	// EnvProbeSeconds turns idle probing on; zero or unset keeps it off.
	EnvProbeSeconds = "NVPAIR_TPOT_PROBE_SECONDS"
	// EnvStatePath enables remembering measured rates across restarts.
	EnvStatePath = "NVPAIR_TPOT_STATE_PATH"
	// EnvFacadePorts lists loopback ports this machine's proxies listen on, so a
	// probe never points at one.
	EnvFacadePorts = "NVPAIR_FACADE_PORTS"

	defaultListenAddress = "127.0.0.1:8261"
	// defaultProbeInterval keeps the idle probe on out of the box: a host that has
	// carried traffic and is now idle measures its own rate every half minute.
	// Setting the interval to zero turns it off.
	defaultProbeInterval = 30 * time.Second
	defaultQualityURL    = "http://127.0.0.1:8200"
	defaultLambda        = 0.1
	defaultLoadPath      = "default"
)

// hostConfig overrides what discovery reports for one host. Keys are host
// UUIDs, the values the proxy lists as hosts.
type hostConfig struct {
	// Model is the registry name of the model the host serves. It is required
	// when the host advertises more than one model.
	Model string `json:"model"`
	// Slots is how many requests the host's engine runs at the same time.
	// Zero leaves the estimator's default in place.
	Slots int `json:"slots"`
	// LoadBytesPerSecond is how fast the host reads model weights while
	// loading them.
	LoadBytesPerSecond float64 `json:"load_bytes_per_second"`
	// TPOTMs is this host's per-token decode time in milliseconds, used when no
	// measurement is available.
	TPOTMs *float64 `json:"tpot_ms"`
	// ModelTPOTMs overrides TPOTMs for individual models served by this host.
	ModelTPOTMs map[string]float64 `json:"model_tpot_ms"`
}

// modelConfig describes the weights of one model for the loading estimate.
// Keys are registry model names.
type modelConfig struct {
	WeightBytes int64 `json:"weight_bytes"`
	// LoadPath names the storage a load reads from. A host's loading speed
	// applies to every path. It defaults to "default".
	LoadPath string `json:"load_path"`
	// TPOTMs is the model's per-token decode time in milliseconds, the weakest
	// source after observations, the calibration table and host overrides.
	TPOTMs *float64 `json:"tpot_ms"`
}

type configFile struct {
	Lambda        *float64               `json:"lambda"`
	DecodeSeconds *float64               `json:"decode_seconds"`
	DefaultSlots  *int                   `json:"default_slots"`
	Hosts         map[string]hostConfig  `json:"hosts"`
	Models        map[string]modelConfig `json:"models"`
	// Decode model artifacts. Relative paths resolve against this file's
	// directory, because the broker starts the estimator from its own working
	// directory.
	DecodeModel    string `json:"decode_model"`
	DecodeVocab    string `json:"decode_vocab"`
	DecodeLibrary  string `json:"decode_library"`
	DecodeMetadata string `json:"decode_metadata"`
	// Latency-routing measurement settings.
	TpotStatePath    string            `json:"tpot_state_path"`
	TpotMaxMs        *float64          `json:"tpot_max_ms"`
	TpotProbeSeconds *int              `json:"tpot_probe_seconds"`
	TpotProbeTokens  *int              `json:"tpot_probe_tokens"`
	LocalHostUUID    string            `json:"local_host_uuid"`
	LocalEngines     map[string]string `json:"local_engines"`
	FacadePorts      []int             `json:"facade_ports"`
}

// Config holds the estimator's settings.
type Config struct {
	// ListenAddress is the loopback host:port the estimator serves on.
	ListenAddress string
	// QualityURL is mf_router's base URL.
	QualityURL string
	// Lambda converts seconds into quality points: score = quality - lambda * seconds.
	Lambda float64
	// Decode is how long one response is assumed to take to generate.
	Decode time.Duration
	// DefaultSlots is the slot count of a host without its own setting.
	DefaultSlots int
	Hosts        map[string]hostConfig
	Models       map[string]modelConfig

	// Decode model artifacts. Empty DecodeModel keeps the constant decode time.
	DecodeModel    string
	DecodeVocab    string
	DecodeLibrary  string
	DecodeMetadata string
	// BaseDir is the directory of the config file, the anchor for relative
	// artifact paths.
	BaseDir string
	// DecodeTTL bounds how long one prediction is reused across retries.
	DecodeTTL time.Duration
	// TpotObservationTTL and TpotProbeTTL bound how long a measured per-token
	// decode time stays usable. They differ because a live measurement reflects
	// current load while an idle probe describes a state that may already be gone.
	TpotObservationTTL time.Duration
	TpotProbeTTL       time.Duration
	// TpotMax is the slowest per-token time accepted from an engine, which keeps
	// a misreported frame out of the estimate.
	TpotMax time.Duration
	// TpotStatePath is where measured levels are remembered across restarts. An
	// empty path disables persistence.
	TpotStatePath string
	// TpotProbeInterval is how often an idle host is probed. Zero disables probing.
	TpotProbeInterval time.Duration
	// TpotProbeTokens is how many tokens one probe generates.
	TpotProbeTokens int
	// TpotProbeTimeout bounds one probe.
	TpotProbeTimeout time.Duration
	// LocalHostUUID is this machine's node id, the key probe samples are stored
	// under. Empty disables probing.
	LocalHostUUID string
	// LocalEngines maps an engine name to its loopback base URL.
	LocalEngines map[string]string
	// FacadePorts are ports a proxy facade listens on; a probe must avoid them.
	FacadePorts []int
	// Per-host and per-model decode times, in the order the estimator consults
	// them after live observations and the calibration table.
	HostTPOT      map[string]time.Duration
	HostModelTPOT map[string]map[string]time.Duration
	ModelTPOT     map[string]time.Duration
}

// LoadConfig reads the estimator's settings from the environment and from the
// optional JSON file EnvConfigPath names.
func LoadConfig(getenv func(string) string) (Config, error) {
	config := Config{
		ListenAddress: defaultListenAddress,
		QualityURL:    defaultQualityURL,
		Lambda:        defaultLambda,
		Decode:        2 * time.Second,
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
		LocalEngines:       map[string]string{},
		HostTPOT:           map[string]time.Duration{},
		HostModelTPOT:      map[string]map[string]time.Duration{},
		ModelTPOT:          map[string]time.Duration{},
	}
	if raw := getenv(EnvListenAddress); raw != "" {
		address, err := listenAddress(raw)
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", EnvListenAddress, err)
		}
		config.ListenAddress = address
	}
	if raw := getenv(EnvQualityURL); raw != "" {
		base, err := httpURL(raw)
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", EnvQualityURL, err)
		}
		config.QualityURL = base
	}
	if raw := getenv(EnvNodeID); raw != "" {
		config.LocalHostUUID = raw
	}
	if raw := getenv(EnvLocalEngines); raw != "" {
		engines := map[string]string{}
		if err := json.Unmarshal([]byte(raw), &engines); err != nil {
			return Config{}, fmt.Errorf("%s: %w", EnvLocalEngines, err)
		}
		for engine, base := range engines {
			parsed, err := loopbackURL(base)
			if err != nil {
				return Config{}, fmt.Errorf("%s[%q]: %w", EnvLocalEngines, engine, err)
			}
			config.LocalEngines[engine] = parsed
		}
	}
	if raw := getenv(EnvProbeSeconds); raw != "" {
		seconds, err := strconv.Atoi(raw)
		if err != nil || seconds < 0 {
			return Config{}, fmt.Errorf("%s: %q is not a whole number of seconds", EnvProbeSeconds, raw)
		}
		config.TpotProbeInterval = time.Duration(seconds) * time.Second
	}
	if raw := getenv(EnvStatePath); raw != "" {
		config.TpotStatePath = raw
	}
	if raw := getenv(EnvFacadePorts); raw != "" {
		for _, field := range strings.Split(raw, ",") {
			field = strings.TrimSpace(field)
			if field == "" {
				continue
			}
			port, err := strconv.Atoi(field)
			if err != nil || port <= 0 || port > 65535 {
				return Config{}, fmt.Errorf("%s: %q is not a port", EnvFacadePorts, field)
			}
			config.FacadePorts = append(config.FacadePorts, port)
		}
	}
	if path := getenv(EnvConfigPath); path != "" {
		if err := config.readFile(path); err != nil {
			return Config{}, err
		}
	}
	if config.TpotStatePath == "" {
		// Remembering what this host measured is the point of persistence, so it
		// defaults on; "none" in the setting is the way to opt out.
		if path, err := appdir.Path("estimator", "tpot-state.json"); err == nil {
			config.TpotStatePath = path
		}
	}
	if err := config.rejectFacadeProbes(); err != nil {
		return Config{}, err
	}
	if err := config.validate(); err != nil {
		return Config{}, err
	}
	return config, nil
}

func (c *Config) readFile(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("%s: %w", EnvConfigPath, err)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	// A misspelled key would silently leave a setting at its default.
	decoder.DisallowUnknownFields()
	var file configFile
	if err := decoder.Decode(&file); err != nil {
		return fmt.Errorf("%s: %w", EnvConfigPath, err)
	}
	if file.Lambda != nil {
		c.Lambda = *file.Lambda
	}
	if file.DecodeSeconds != nil {
		seconds := *file.DecodeSeconds
		if !(seconds > 0) || math.IsInf(seconds, 0) {
			return fmt.Errorf("%s: decode_seconds must be a finite number greater than zero", EnvConfigPath)
		}
		c.Decode = time.Duration(seconds * float64(time.Second))
	}
	if file.DefaultSlots != nil {
		c.DefaultSlots = *file.DefaultSlots
	}
	for host, settings := range file.Hosts {
		c.Hosts[host] = settings
	}
	for name, settings := range file.Models {
		c.Models[name] = settings
	}
	if dir, err := filepath.Abs(path); err == nil {
		c.BaseDir = filepath.Dir(dir)
	}
	c.applyDecodePaths(file)
	if file.TpotStatePath == "none" {
		c.TpotStatePath = "none"
	} else if file.TpotStatePath != "" {
		c.TpotStatePath = resolveAgainst(c.BaseDir, file.TpotStatePath)
	}
	if file.TpotMaxMs != nil && *file.TpotMaxMs > 0 {
		c.TpotMax = time.Duration(*file.TpotMaxMs * float64(time.Millisecond))
	}
	if file.TpotProbeSeconds != nil {
		if *file.TpotProbeSeconds < 0 {
			return fmt.Errorf("%s: tpot_probe_seconds must not be negative", EnvConfigPath)
		}
		c.TpotProbeInterval = time.Duration(*file.TpotProbeSeconds) * time.Second
	}
	if file.TpotProbeTokens != nil && *file.TpotProbeTokens >= minSampleTokens {
		c.TpotProbeTokens = *file.TpotProbeTokens
	}
	if file.LocalHostUUID != "" {
		c.LocalHostUUID = file.LocalHostUUID
	}
	for engine, base := range file.LocalEngines {
		parsed, err := loopbackURL(base)
		if err != nil {
			return fmt.Errorf("%s: local_engines[%q]: %w", EnvConfigPath, engine, err)
		}
		c.LocalEngines[engine] = parsed
	}
	for _, port := range file.FacadePorts {
		c.FacadePorts = append(c.FacadePorts, port)
	}
	return nil
}

// applyDecodePaths resolves the decode artifacts against the config directory and
// fills the defaults that sit beside the model. A path that cannot be resolved
// stays empty, which the estimator treats as "decode unavailable".
func (c *Config) applyDecodePaths(file configFile) {
	resolve := func(path string) string {
		if path == "" || filepath.IsAbs(path) || c.BaseDir == "" {
			return path
		}
		return filepath.Join(c.BaseDir, path)
	}
	c.DecodeModel = resolve(file.DecodeModel)
	c.DecodeVocab = resolve(file.DecodeVocab)
	c.DecodeLibrary = resolve(file.DecodeLibrary)
	c.DecodeMetadata = resolve(file.DecodeMetadata)

	if c.DecodeModel != "" {
		dir := filepath.Dir(c.DecodeModel)
		if c.DecodeVocab == "" {
			c.DecodeVocab = filepath.Join(dir, "vocab.txt")
		}
		if c.DecodeMetadata == "" {
			c.DecodeMetadata = filepath.Join(dir, "metadata.json")
		}
	}

	for host, settings := range file.Hosts {
		if duration, ok := decodeMillis(settings.TPOTMs, "hosts["+host+"].tpot_ms"); ok {
			c.HostTPOT[host] = duration
		}
		for model, ms := range settings.ModelTPOTMs {
			duration, ok := decodeMillis(&ms, "hosts["+host+"].model_tpot_ms["+model+"]")
			if !ok {
				continue
			}
			if c.HostModelTPOT[host] == nil {
				c.HostModelTPOT[host] = map[string]time.Duration{}
			}
			c.HostModelTPOT[host][model] = duration
		}
	}
	for model, settings := range file.Models {
		if duration, ok := decodeMillis(settings.TPOTMs, "models["+model+"].tpot_ms"); ok {
			c.ModelTPOT[model] = duration
		}
	}
}

// decodeMillis converts a configured millisecond value, warning and skipping one
// that is unusable. A bad per-host number must not stop the estimator: it only
// removes one source from the decode fallback chain.
func decodeMillis(value *float64, name string) (time.Duration, bool) {
	if value == nil {
		return 0, false
	}
	if math.IsNaN(*value) || math.IsInf(*value, 0) || *value <= 0 {
		slog.Warn("ignoring unusable decode time", "setting", name, "value", *value)
		return 0, false
	}
	return time.Duration(*value * float64(time.Millisecond)), true
}

// listenAddress checks that an address is an HTTP URL on this machine and
// returns its host and port. Scoring requests carry what users send to the
// model, so the estimator must not listen where other machines can reach it.
func listenAddress(raw string) (string, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", err
	}
	if parsed.Scheme != "http" {
		return "", fmt.Errorf("%q is not an HTTP address", raw)
	}
	host := parsed.Hostname()
	if strings.EqualFold(host, "localhost") {
		host = "127.0.0.1"
	}
	if ip := net.ParseIP(host); host == "" || ip == nil || !ip.IsLoopback() {
		return "", fmt.Errorf("%q is not a loopback address such as http://127.0.0.1:8261", raw)
	}
	_, port, err := net.SplitHostPort(parsed.Host)
	if err != nil || port == "" {
		return "", fmt.Errorf("%q has no port", raw)
	}
	return net.JoinHostPort(host, port), nil
}

func (c Config) validate() error {
	switch {
	case math.IsNaN(c.Lambda) || math.IsInf(c.Lambda, 0) || c.Lambda < 0:
		return fmt.Errorf("lambda must be a finite number that is not negative")
	case c.Decode <= 0:
		return fmt.Errorf("decode_seconds must be greater than zero")
	case c.DefaultSlots < 1:
		return fmt.Errorf("default_slots must be at least 1")
	}
	for host, config := range c.Hosts {
		switch {
		case host == "":
			return fmt.Errorf("hosts contains an empty host")
		case config.Slots < 0:
			return fmt.Errorf("hosts[%q].slots must not be negative", host)
		case config.LoadBytesPerSecond < 0 || math.IsNaN(config.LoadBytesPerSecond) || math.IsInf(config.LoadBytesPerSecond, 0):
			return fmt.Errorf("hosts[%q].load_bytes_per_second must be a number that is not negative", host)
		}
	}
	for name, model := range c.Models {
		if name == "" || model.WeightBytes <= 0 {
			return fmt.Errorf("models[%q].weight_bytes must be greater than zero", name)
		}
	}
	return nil
}

// resolveAgainst joins a relative path onto the config file's directory.
func resolveAgainst(baseDir, path string) string {
	if path == "" || filepath.IsAbs(path) || baseDir == "" {
		return path
	}
	return filepath.Join(baseDir, path)
}

// loopbackURL accepts only a loopback HTTP address. A probe is a real request to
// an engine, so pointing it at another machine or at the proxy's own listener
// would either reach nothing or create the workload the measurement is meant to
// observe.
func loopbackURL(raw string) (string, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", err
	}
	if parsed.Scheme != "http" {
		return "", fmt.Errorf("%q is not an HTTP address", raw)
	}
	host := parsed.Hostname()
	if strings.EqualFold(host, "localhost") {
		host = "127.0.0.1"
	}
	if ip := net.ParseIP(host); host == "" || ip == nil || !ip.IsLoopback() {
		return "", fmt.Errorf("%q is not a loopback address", raw)
	}
	return parsed.String(), nil
}

// rejectFacadeProbes refuses a probe target that is this machine's own proxy or the
// estimator's own listener. Probing a facade would create a workload, which would
// then feed back into the very measurements the probe is meant to provide.
func (c Config) rejectFacadeProbes() error {
	blocked := map[int]bool{}
	for _, port := range c.FacadePorts {
		blocked[port] = true
	}
	if _, port, err := net.SplitHostPort(c.ListenAddress); err == nil {
		if value, convErr := strconv.Atoi(port); convErr == nil {
			blocked[value] = true
		}
	}
	for engine, base := range c.LocalEngines {
		parsed, err := url.Parse(base)
		if err != nil {
			continue
		}
		if _, port, err := net.SplitHostPort(parsed.Host); err == nil {
			if value, convErr := strconv.Atoi(port); convErr == nil && blocked[value] {
				return fmt.Errorf("local_engines[%q] points at a proxy port (%d)", engine, value)
			}
		}
	}
	return nil
}
