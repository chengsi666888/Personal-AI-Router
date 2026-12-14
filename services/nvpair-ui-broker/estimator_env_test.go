// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func clearEnginePorts(b *Broker) {
	for _, profile := range engineProxyProfiles {
		b.engineProxy(profile).backendPort.Store(0)
	}
}

// The estimator cannot discover which host it is or where the engines listen, so
// the broker has to hand both over when it starts the process.
func TestBroker_EstimatorEnvNamesTheNodeAndItsEngines(t *testing.T) {
	broker := &Broker{nodeID: "host-a"}
	clearEnginePorts(broker)
	profile := engineProxyProfiles[0]
	broker.engineProxy(profile).backendPort.Store(11435)

	env := broker.estimatorEnv()

	assert.Contains(t, env, "NVPAIR_NODE_ID=host-a")
	var encoded string
	for _, entry := range env {
		if strings.HasPrefix(entry, "NVPAIR_LOCAL_ENGINES=") {
			encoded = strings.TrimPrefix(entry, "NVPAIR_LOCAL_ENGINES=")
		}
	}
	require.NotEmpty(t, encoded)
	engines := map[string]string{}
	require.NoError(t, json.Unmarshal([]byte(encoded), &engines))
	assert.Equal(t, "http://127.0.0.1:11435", engines[profile.Name])
}

func TestBroker_EstimatorEnvOmitsWhatItDoesNotKnow(t *testing.T) {
	broker := &Broker{}
	clearEnginePorts(broker)

	if env := broker.estimatorEnv(); len(env) != 0 {
		t.Fatalf("env = %v, want nothing without a node id or a live engine", env)
	}
}
