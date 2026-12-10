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

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// rotationStep happens at second at. It runs Pick over heads and expects the
// queue of want, or none when want is empty. Instead, ended ends that request's
// response with outputTokens, abandoned abandons it, arrives lets a request arrive without
// reaching the head of its queue, and removePod removes that pod.
type rotationStep struct {
	at           int
	heads        []queuedRequest
	want         string
	ended        string
	outputTokens int
	abandoned    string
	arrives      *queuedRequest
	removePod    string
}

// TestRotation runs with 4-token blocks, a 400-token CPU tier, so a seat budget
// of 95 blocks per pod, a GPU space that never holds a request back, a quantum
// of 2 completed requests, and an idle time of 20 s.
func TestRotation(t *testing.T) {
	queued := func(id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived}
	}
	pick := func(at int, want string, heads ...queuedRequest) rotationStep {
		return rotationStep{at: at, heads: heads, want: want}
	}
	ended := func(at int, id string) rotationStep { return rotationStep{at: at, ended: id} }
	big := tokenRange(1, 360)      // 90 blocks
	waiter := tokenRange(501, 540) // 10 blocks
	quantumDone := []rotationStep{
		pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
		pick(2, "A2", queued("A2", "A", big, 2)), ended(3, "A2"),
	}
	tests := []struct {
		name             string
		params           string
		pods             int
		steps            []rotationStep
		wantSeatedBlocks int
	}{
		{
			name:             "quantum_done_session_leaves_for_a_waiter_seated_in_the_same_pass",
			steps:            append(quantumDone[:4:4], pick(4, "W1", queued("W1", "W", waiter, 4))),
			wantSeatedBlocks: 10,
		},
		{
			name: "session_short_of_its_quantum_keeps_its_seat",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(4, "", queued("W1", "W", waiter, 4)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name:             "nobody_waiting_keeps_the_seats",
			steps:            append(quantumDone[:4:4], pick(4, "A3", queued("A3", "A", big, 4))),
			wantSeatedBlocks: 90,
		},
		{
			name: "idle_thread_goes_before_a_quantum_done_session",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 460), 1)),
				ended(2, "B1"),
				ended(3, "A1"),
				pick(4, "A2", queued("A2", "A", tokenRange(1, 200), 4)), ended(5, "A2"),
				pick(29, "A3", queued("A3", "A", tokenRange(1, 200), 29)),
				pick(30, "W1", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 60,
		},
		{
			name: "idle_time_counts_from_the_end_of_the_last_request",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(20, "", queued("W1", "W", waiter, 20)),
				ended(25, "A1"),
				pick(30, "", queued("W1", "W", waiter, 20)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "thread_with_a_waiting_request_is_not_idle",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				{at: 2, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: big, arrived: 2}},
				pick(30, "", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "abandoned_waiting_request_leaves_the_thread_idle",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				{at: 2, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: big, arrived: 2}},
				{at: 3, abandoned: "A2"},
				pick(30, "W1", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 10,
		},
		{
			name:   "rotated_session_rejoins_behind_a_session_already_waiting",
			params: `"quantum":1,"maxInFlightRequestsPerSession":1`,
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", big, 2)),
				pick(6, "W1", queued("A3", "A", big, 3), queued("W1", "W", waiter, 4), queued("X1", "X", tokenRange(601, 640), 5)),
				pick(7, "X1", queued("A3", "A", big, 3), queued("X1", "X", tokenRange(601, 640), 5)),
			},
			wantSeatedBlocks: 20,
		},
		{
			name: "pod_over_budget_gives_up_a_seat",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 200), 2)), ended(3, "A2"),
				pick(4, "B1", queued("B1", "B", tokenRange(301, 460), 4)),
				pick(5, "B-sub1", queuedRequest{id: "B-sub1", agent: "B", thread: "B-sub", tokens: tokenRange(601, 640), arrived: 5}),
				pick(6, ""),
			},
			wantSeatedBlocks: 50,
		},
		{
			name: "growth_puts_a_pod_over_budget",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 200), 2)), ended(3, "A2"),
				pick(4, "B1", queued("B1", "B", tokenRange(301, 460), 4)),
				{at: 5, ended: "B1", outputTokens: 40},
				pick(6, ""),
			},
			wantSeatedBlocks: 40,
		},
		{
			name:   "session_seated_the_longest_goes_first",
			params: `"quantum":1`,
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), ended(3, "B1"),
				pick(4, "W1", queued("W1", "W", waiter, 4)),
			},
			wantSeatedBlocks: 50,
		},
		{
			name: "rotated_session_leaves_as_a_whole",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)),
				pick(1, "A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(301, 460), arrived: 1}),
				ended(2, "A1"), ended(3, "A-sub1"),
				pick(4, "W1", queued("W1", "W", waiter, 4)),
			},
			wantSeatedBlocks: 10,
		},
		{
			name:             "rotated_session_is_not_served_in_the_same_pass",
			steps:            append(quantumDone[:4:4], pick(5, "W1", queued("A3", "A", big, 4), queued("W1", "W", waiter, 5))),
			wantSeatedBlocks: 10,
		},
		{
			name:   "re_seated_session_starts_a_new_quantum",
			params: `"quantum":1`,
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(2, "W1", queued("W1", "W", waiter, 2)), ended(3, "W1"),
				pick(4, "A2", queued("A2", "A", big, 4)),
				pick(5, "", queued("X1", "X", tokenRange(601, 640), 5)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "seat_is_given_up_on_the_best_pod_that_has_one_to_give",
			pods: 2,
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 660), 1)), ended(2, "B1"),
				pick(3, "B2", queued("B2", "B", tokenRange(301, 660), 3)), ended(4, "B2"),
				pick(5, "W1", queued("W1", "W", tokenRange(701, 740), 5)),
			},
			wantSeatedBlocks: 100,
		},
		{
			name: "session_of_a_removed_pod_rejoins_at_the_removal",
			pods: 2,
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 316), 1)),
				ended(2, "A1"), ended(2, "B1"),
				{at: 10, removePod: "p1"},
				pick(11, "Y1", queued("A2", "A", tokenRange(1, 16), 5), queued("Y1", "Y", tokenRange(601, 616), 8)),
			},
			wantSeatedBlocks: 8,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := []string{`"blockSizeTokens":4`, `"cpuTierSpaceTokens":400`, `"gpuSpaceTokens":40000`, `"quantum":2`}
			if tt.params != "" {
				params = append(params, tt.params)
			}
			g := newTestScheduler(t, "{"+strings.Join(params, ",")+"}")
			eps := map[string]*fwkdl.ModelServer{}
			for _, name := range []string{"p1", "p2"}[:max(tt.pods, 1)] {
				eps[name] = newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps[name]}))
			}
			tr := newTestTraffic(t, g)
			for i, s := range tt.steps {
				tr.at(s.at)
				switch {
				case s.ended != "":
					tr.respond(s.ended, true, s.outputTokens)
				case s.abandoned != "":
					tr.abandon(s.abandoned)
				case s.arrives != nil:
					tr.arrive(*s.arrives)
				case s.removePod != "":
					require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: eps[s.removePod]}))
				default:
					require.Equal(t, s.want, tr.pick(s.heads...), "step %d", i)
				}
			}
			seated := 0
			for _, p := range g.pods {
				seated += p.seatedSpace.numBlocksUsed()
			}
			require.Equal(t, tt.wantSeatedBlocks, seated)
		})
	}
}
