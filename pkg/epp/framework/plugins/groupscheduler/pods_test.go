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
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func newTestScheduler(t *testing.T, params string) *GroupScheduler {
	t.Helper()
	var dec *json.Decoder
	if params != "" {
		dec = json.NewDecoder(strings.NewReader(params))
	}
	p, err := Factory("gs", dec, nil)
	require.NoError(t, err)
	return p.(*GroupScheduler)
}

func newTestEndpoint(name, role string, m *fwkdl.Metrics) *fwkdl.ModelServer {
	labels := map[string]string{}
	if role != "" {
		labels[bylabel.RoleLabel] = role
	}
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:     types.NamespacedName{Namespace: "default", Name: name},
		Labels: labels,
	}, m)
}

func TestExtract(t *testing.T) {
	decode := newTestEndpoint("a", bylabel.RoleDecode, nil)
	replacement := newTestEndpoint("a", bylabel.RoleDecode, nil)
	relabeled := newTestEndpoint("a", bylabel.RolePrefill, nil)
	unlabeled := newTestEndpoint("b", "", nil)
	prefill := newTestEndpoint("c", bylabel.RolePrefill, nil)
	add := func(ep fwkdl.Endpoint) fwkdl.EndpointEvent {
		return fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}
	}
	del := func(ep fwkdl.Endpoint) fwkdl.EndpointEvent {
		return fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}
	}
	tests := []struct {
		name   string
		events []fwkdl.EndpointEvent
		want   []string
	}{
		{name: "decode_and_unlabeled_pods_are_kept", events: []fwkdl.EndpointEvent{add(decode), add(unlabeled)}, want: []string{"default/a", "default/b"}},
		{name: "prefill_pod_is_ignored", events: []fwkdl.EndpointEvent{add(prefill)}},
		{name: "delete_drops_the_pod", events: []fwkdl.EndpointEvent{add(decode), del(decode)}},
		{name: "stale_delete_keeps_the_replacement", events: []fwkdl.EndpointEvent{add(decode), add(replacement), del(decode)}, want: []string{"default/a"}},
		{name: "pod_relabeled_to_prefill_is_dropped", events: []fwkdl.EndpointEvent{add(decode), add(relabeled)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, "")
			for _, ev := range tt.events {
				require.NoError(t, g.Extract(t.Context(), ev))
			}
			var got []string
			for id := range g.pods {
				got = append(got, id.String())
			}
			require.ElementsMatch(t, tt.want, got)
		})
	}
}

func TestSpaces(t *testing.T) {
	metrics := func(blockSize, gpuBlocks, tierTokens int) *fwkdl.Metrics {
		return &fwkdl.Metrics{CacheBlockSize: blockSize, CacheNumBlocks: gpuBlocks, KvCacheMaxTokenCapacity: tierTokens}
	}
	tests := []struct {
		name    string
		params  string
		metrics *fwkdl.Metrics
		wantGPU int
		wantCPU int
		// wantSeatBudget and wantGPUBudget are the default shares, 80 % of each
		// space, in 64-token blocks.
		wantSeatBudget int
		wantGPUBudget  int
	}{
		{name: "configured_spaces_win", params: `{"gpuSpaceTokens":1000,"cpuTierSpaceTokens":5000}`, metrics: metrics(16, 100, 6400), wantGPU: 1000, wantCPU: 5000},
		{name: "spaces_read_from_pod", metrics: metrics(16, 100, 6400), wantGPU: 1600, wantCPU: 6400, wantSeatBudget: 80, wantGPUBudget: 20},
		{name: "no_tier_means_cpu_tier_equals_gpu", metrics: metrics(16, 100, 0), wantGPU: 1600, wantCPU: 1600},
		{name: "cpu_tier_follows_configured_gpu", params: `{"gpuSpaceTokens":1000}`, metrics: metrics(16, 100, 0), wantGPU: 1000, wantCPU: 1000},
		{name: "nothing_reported_yet", metrics: &fwkdl.Metrics{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, tt.params)
			p := &pod{endpoint: newTestEndpoint("a", bylabel.RoleDecode, tt.metrics)}
			gpu, cpu := g.kvSpaceTokens(p)
			require.Equal(t, tt.wantGPU, gpu, "GPU space")
			require.Equal(t, tt.wantCPU, cpu, "CPU tier space")
			if tt.wantSeatBudget != 0 {
				require.Equal(t, tt.wantSeatBudget, g.maxBlocksForSeatedThreads(p), "seat budget")
				require.Equal(t, tt.wantGPUBudget, g.maxBlocksForRunningRequests(p), "GPU budget")
			}
		})
	}
}
