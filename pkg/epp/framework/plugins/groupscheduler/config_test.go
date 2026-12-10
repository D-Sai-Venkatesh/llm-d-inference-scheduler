/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package groupscheduler

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFactoryRejectsInvalidParameters(t *testing.T) {
	tests := []struct {
		name   string
		params string
	}{
		{name: "negative_gpu_space", params: `{"gpuSpaceTokens":-1}`},
		{name: "negative_max_num_seqs", params: `{"maxNumSeqs":-1}`},
		{name: "zero_gpu_space_fraction", params: `{"gpuSpaceFraction":0}`},
		{name: "cpu_tier_space_fraction_above_one", params: `{"cpuTierSpaceFraction":1.5}`},
		{name: "zero_block_size", params: `{"blockSizeTokens":0}`},
		{name: "zero_in_flight_cap", params: `{"maxInFlightRequestsPerSession":0}`},
		{name: "unknown_serving_order", params: `{"servingOrder":"lifo"}`},
		{name: "zero_quantum", params: `{"quantum":0}`},
		{name: "negative_idle_time", params: `{"idleSeconds":-1}`},
		{name: "zero_cleanup_interval", params: `{"cleanupIntervalSeconds":0}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Factory("gs", json.NewDecoder(strings.NewReader(tt.params)), nil)
			require.Error(t, err)
		})
	}
}
