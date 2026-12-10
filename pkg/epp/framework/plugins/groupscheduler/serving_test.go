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
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// servingStep runs Pick over heads and expects the queue of want, or none when
// want is empty. Instead, ended ends that request's response, abandoned
// abandons it, and sent sends that request to the pod sentTo.
type servingStep struct {
	heads     []queuedRequest
	want      string
	ended     string
	abandoned string
	sent      queuedRequest
	sentTo    string
}

// TestServing runs with 4-token blocks, a GPU space of 400 tokens, so a budget
// of 80 blocks per pod, and unless a row sets it, a CPU tier large enough never
// to hold a request back.
func TestServing(t *testing.T) {
	queued := func(id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived}
	}
	pick := func(want string, heads ...queuedRequest) servingStep {
		return servingStep{heads: heads, want: want}
	}
	ended := func(id string) servingStep { return servingStep{ended: id} }
	a1 := queued("A1", "A", tokenRange(1, 280), 0)   // 70 blocks
	b1 := queued("B1", "B", tokenRange(301, 348), 1) // 12 blocks
	tests := []struct {
		name              string
		params            string
		pods              int
		steps             []servingStep
		wantRunningBlocks map[string]int
		wantSeatedBlocks  map[string]int
	}{
		{
			name:              "request_waits_while_the_gpu_is_full",
			steps:             []servingStep{pick("A1", a1), pick("", b1)},
			wantRunningBlocks: map[string]int{"p1": 70},
		},
		{
			name:   "session_seated_while_waiting_for_the_gpu_takes_its_cpu_tier_space",
			params: `"cpuTierSpaceTokens":400`,
			steps: []servingStep{
				pick("A1", a1),
				pick("", b1),
				pick("", b1, queued("C1", "C", tokenRange(401, 464), 2)),
			},
			wantSeatedBlocks: map[string]int{"p1": 82},
		},
		{
			name:  "ended_request_frees_its_gpu_space",
			steps: []servingStep{pick("A1", a1), pick("", b1), ended("A1"), pick("B1", b1)},
		},
		{
			name:  "abandoned_request_frees_its_gpu_space",
			steps: []servingStep{pick("A1", a1), {abandoned: "A1"}, pick("B1", b1)},
		},
		{
			name:  "any_request_goes_when_nothing_runs",
			steps: []servingStep{pick("A1", queued("A1", "A", tokenRange(1, 800), 0))},
		},
		{
			name: "first_request_in_order_holds_the_pod",
			steps: []servingStep{
				pick("A1", a1),
				pick("", b1, queued("C1", "C", tokenRange(401, 404), 2)),
				pick("", b1, queued("C1", "C", tokenRange(401, 404), 2)),
				ended("A1"),
				pick("B1", b1, queued("C1", "C", tokenRange(401, 404), 2)),
			},
		},
		{
			name: "blocks_shared_by_running_requests_count_once",
			steps: []servingStep{
				pick("A1", a1),
				pick("A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(1, 300), arrived: 1}),
			},
			wantRunningBlocks: map[string]int{"p1": 75},
		},
		{
			name:   "max_num_seqs_limits_the_pod",
			params: `"maxNumSeqs":1`,
			steps:  []servingStep{pick("A1", queued("A1", "A", tokenRange(1, 16), 0)), pick("", queued("B1", "B", tokenRange(301, 316), 1))},
		},
		{
			name:   "session_at_its_in_flight_cap_waits",
			params: `"maxInFlightRequestsPerSession":1`,
			steps: []servingStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick("", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(101, 116), arrived: 1}),
			},
		},
		{
			name: "oldest_request_across_pods_goes_first",
			pods: 2,
			steps: []servingStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick("B1", queued("B1", "B", tokenRange(301, 316), 1)),
				pick("B2", queued("A2", "A", tokenRange(1, 20), 3), queued("B2", "B", tokenRange(301, 320), 2)),
			},
			wantRunningBlocks: map[string]int{"p1": 4, "p2": 5},
		},
		{
			name: "least_recently_served_session_goes_first",
			steps: []servingStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick("B1", queued("B1", "B", tokenRange(301, 316), 1)),
				ended("A1"), ended("B1"),
				pick("A2", queued("B2", "B", tokenRange(301, 320), 2), queued("A2", "A", tokenRange(1, 20), 3)),
			},
		},
		{
			name:   "fcfs_serves_the_request_that_arrived_first",
			params: `"servingOrder":"fcfs"`,
			steps: []servingStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick("B1", queued("B1", "B", tokenRange(301, 316), 1)),
				ended("A1"), ended("B1"),
				pick("B2", queued("B2", "B", tokenRange(301, 320), 2), queued("A2", "A", tokenRange(1, 20), 3)),
			},
		},
		{
			name: "request_sent_to_another_pod_moves_its_gpu_space",
			pods: 2,
			steps: []servingStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				{sent: queued("A1", "A", tokenRange(1, 16), 0), sentTo: "p2"},
			},
			wantRunningBlocks: map[string]int{"p1": 0, "p2": 4},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := []string{`"blockSizeTokens":4`, `"gpuSpaceTokens":400`, `"cpuTierSpaceTokens":40000`}
			if tt.params != "" {
				params = append(params, tt.params)
			}
			g := newTestScheduler(t, "{"+strings.Join(params, ",")+"}")
			names := []string{"p1", "p2"}[:max(tt.pods, 1)]
			for _, name := range names {
				ep := newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			}
			start := time.Now()
			for i, s := range tt.steps {
				switch {
				case s.ended != "":
					g.ResponseBody(t.Context(), newTestRequest(t, g, s.ended, "", "", nil), &fwkrh.Response{EndOfStream: true}, nil)
				case s.abandoned != "":
					g.RequestAbandoned(t.Context(), newTestRequest(t, g, s.abandoned, "", "", nil))
				case s.sentTo != "":
					request := newTestRequest(t, g, s.sent.id, s.sent.agent, s.sent.thread, s.sent.tokens)
					require.NoError(t, g.PreRequest(t.Context(), request, sentToPod(s.sentTo)))
				default:
					require.Equal(t, s.want, pickOnce(t, g, start, s.heads), "step %d", i)
				}
			}
			if tt.wantRunningBlocks != nil {
				got := map[string]int{}
				for id, p := range g.pods {
					got[id.Name] = p.runningSpace.numBlocksUsed()
				}
				require.Equal(t, tt.wantRunningBlocks, got)
			}
			if tt.wantSeatedBlocks != nil {
				got := map[string]int{}
				for id, p := range g.pods {
					got[id.Name] = p.seatedSpace.numBlocksUsed()
				}
				require.Equal(t, tt.wantSeatedBlocks, got)
			}
		})
	}
}
