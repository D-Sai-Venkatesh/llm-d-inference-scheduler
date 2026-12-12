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
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// TestRotation runs with 4-token blocks, a 400-token CPU tier, so a seat budget
// of 95 blocks per pod, a GPU space that never holds a request back, a quantum
// of 2 completed requests, and an idle time of 20 s.
// TestOverBudget checks that a pod is over its seat budget only by what its
// seated threads hold and the responses they got: the growth admission keeps
// room for is not yet there.
func TestOverBudget(t *testing.T) {
	tests := []struct {
		name               string
		lastResponseTokens int
		lastGrowthTokens   int
		want               bool
	}{
		{name: "response_between_turns_puts_the_pod_over", lastResponseTokens: 40, want: true},
		{name: "expected_growth_alone_does_not", lastGrowthTokens: 40},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"cpuTierSpaceFraction":0.95}`)
			ep := newTestEndpoint("p1", bylabel.RoleDecode, nil)
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			p := g.pods[ep.GetMetadata().ID]
			g.resizeCacheToCPUTier(p)
			call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "b", "", "", tokenRange(1, 360)), trackedCallKey)
			require.True(t, ok)
			th := &thread{seat: p, lastResponseTokens: tt.lastResponseTokens, lastGrowthTokens: tt.lastGrowthTokens, blocksOnSeat: call.blocks.prompts}
			p.seatedThreads[th] = struct{}{}
			p.seatedSpace.replacePrompts(nil, th.blocksOnSeat) // 90 of 95 blocks
			require.Equal(t, tt.want, g.isOverBudget(p))
		})
	}
}

func TestRotation(t *testing.T) {
	queued := func(id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived}
	}
	pick := func(at int, want string, heads ...queuedRequest) trafficStep {
		return trafficStep{at: at, heads: heads, want: want}
	}
	ended := func(at int, id string) trafficStep { return trafficStep{at: at, ended: id} }
	big := tokenRange(1, 360)      // 90 blocks
	waiter := tokenRange(501, 540) // 10 blocks
	sent := func(at int, id, pod string) trafficStep { return trafficStep{at: at, sent: id, sentTo: pod} }
	x2, y2 := queued("X2", "X", tokenRange(1, 200), 5), queued("Y2", "Y", tokenRange(1001, 1168), 5)
	protectTraffic := []trafficStep{
		pick(0, "X1", queued("X1", "X", tokenRange(1, 120), 0)), sent(0, "X1", "p1"), ended(0, "X1"),
		pick(1, "V1", queued("V1", "V", tokenRange(5001, 5360), 1)), sent(1, "V1", "p2"), ended(1, "V1"),
		pick(2, "Y1", queued("Y1", "Y", tokenRange(1001, 1160), 2)), sent(2, "Y1", "p1"), ended(2, "Y1"),
		pick(3, "Z1", queued("Z1", "Z", tokenRange(2001, 2100), 3)), sent(3, "Z1", "p1"), ended(3, "Z1"),
		pick(4, "Yb1", queuedRequest{id: "Yb1", agent: "Y", thread: "Yb", tokens: tokenRange(2001, 2104), arrived: 4}),
		sent(4, "Yb1", "p1"), ended(4, "Yb1"),
	}
	claimTraffic := []trafficStep{
		pick(0, "X0", queued("X0", "X", tokenRange(1, 2400), 0)), sent(0, "X0", "p1"), ended(0, "X0"),
		pick(1, "Y0", queued("Y0", "Y", tokenRange(100001, 102000), 1)), sent(1, "Y0", "p2"), ended(1, "Y0"),
		pick(2, "S0", queued("S0", "S", tokenRange(200001, 200800), 2)), sent(2, "S0", "p2"), ended(2, "S0"),
		pick(3, "", queued("W0", "W", tokenRange(300001, 301600), 3)),
	}
	quantumDone := []trafficStep{
		pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
		pick(2, "A2", queued("A2", "A", big, 2)), ended(3, "A2"),
	}
	tests := []struct {
		name             string
		params           string
		pods             int
		steps            []trafficStep
		wantSeatedBlocks int
		check            func(t *testing.T, g *GroupScheduler)
	}{
		{
			// A returns at 4 after losing its seat to B; C is new and arrives at 5.
			name:   "newcomer_takes_the_freed_seat_before_a_returner_that_joined_earlier",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), sent(0, "A1", "p1"), ended(1, "A1"),
				pick(2, "B1", queued("B1", "B", tokenRange(2001, 2360), 2)), sent(2, "B1", "p1"), ended(3, "B1"),
				pick(6, "C1", queued("A2", "A", big, 4), queued("C1", "C", tokenRange(4001, 4360), 5)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name:             "quantum_done_session_leaves_for_a_waiter_seated_in_the_same_pass",
			steps:            append(quantumDone[:4:4], pick(4, "W1", queued("W1", "W", waiter, 4))),
			wantSeatedBlocks: 10,
		},
		{
			name: "session_short_of_its_quantum_keeps_its_seat",
			steps: []trafficStep{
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
			steps: []trafficStep{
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
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(20, "", queued("W1", "W", waiter, 20)),
				ended(25, "A1"),
				pick(30, "", queued("W1", "W", waiter, 20)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "thread_with_a_waiting_request_is_not_idle",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				{at: 2, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: big, arrived: 2}},
				pick(30, "", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "abandoning_a_request_twice_counts_once",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				{at: 2, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: big, arrived: 2}},
				{at: 3, arrives: &queuedRequest{id: "A3", agent: "A", thread: "A", tokens: big, arrived: 3}},
				{at: 4, abandoned: "A3"}, {at: 5, abandoned: "A3"},
				pick(30, "", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "abandoned_waiting_request_leaves_the_thread_idle",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				{at: 2, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: big, arrived: 2}},
				{at: 3, abandoned: "A2"},
				pick(30, "W1", queued("W1", "W", waiter, 30)),
			},
			wantSeatedBlocks: 10,
		},
		{
			name:   "rotated_session_rejoins_behind_a_session_already_waiting",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", big, 2)),
				pick(6, "W1", queued("A3", "A", big, 3), queued("W1", "W", waiter, 4), queued("X1", "X", tokenRange(601, 640), 5)),
				pick(7, "X1", queued("A3", "A", big, 3), queued("X1", "X", tokenRange(601, 640), 5)),
			},
			wantSeatedBlocks: 20,
		},
		{
			name: "new_thread_that_fits_nowhere_has_a_seat_given_up_for_it",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 200), 2)), ended(3, "A2"),
				pick(4, "B1", queued("B1", "B", tokenRange(301, 460), 4)),
				pick(5, "B-sub1", queuedRequest{id: "B-sub1", agent: "B", thread: "B-sub", tokens: tokenRange(601, 640), arrived: 5}),
				pick(6, ""),
			},
			wantSeatedBlocks: 50,
		},
		{
			name: "new_thread_goes_before_a_waiting_session",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 200), 2)), ended(3, "A2"),
				pick(4, "B1", queued("B1", "B", tokenRange(301, 460), 4)),
				pick(5, "B-sub1", queued("W1", "W", tokenRange(701, 900), 4),
					queuedRequest{id: "B-sub1", agent: "B", thread: "B-sub", tokens: tokenRange(601, 640), arrived: 5}),
			},
			wantSeatedBlocks: 50,
		},
		{
			name: "one_seat_is_given_up_per_pass_for_a_new_thread_and_a_waiting_session",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 100), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 100), 2)), ended(3, "A2"),
				pick(4, "C1", queued("C1", "C", tokenRange(201, 300), 4)), ended(5, "C1"),
				pick(6, "C2", queued("C2", "C", tokenRange(201, 300), 6)), ended(7, "C2"),
				pick(8, "B1", queued("B1", "B", tokenRange(301, 460), 8)),
				pick(9, "B-sub1", queued("W1", "W", tokenRange(701, 800), 9),
					queuedRequest{id: "B-sub1", agent: "B", thread: "B-sub", tokens: tokenRange(601, 640), arrived: 9}),
			},
			wantSeatedBlocks: 75,
		},
		{
			name: "waiting_session_waits_behind_a_new_thread_that_fits_nowhere",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(1, "", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(601, 680), arrived: 1},
					queued("W1", "W", tokenRange(701, 716), 1)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name: "new_thread_of_a_quantum_done_session_waits_behind_a_waiting_session",
			steps: append(quantumDone[:4:4], pick(4, "W1",
				queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(601, 640), arrived: 4},
				queued("W1", "W", waiter, 4))),
			wantSeatedBlocks: 10,
		},
		{
			// The over-budget pass gives up I's seat, so none is given up for W.
			name: "new_thread_of_a_quantum_done_session_takes_no_room_while_a_session_waits",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 40), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 40), 2)), ended(3, "A2"),
				pick(4, "A3", queued("A3", "A", tokenRange(1, 40), 4)),
				pick(5, "I1", queued("I1", "I", tokenRange(901, 1180), 5)),
				{at: 6, ended: "I1", outputTokens: 80},
				pick(30, "", queued("W1", "W", tokenRange(1201, 1560), 20),
					queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(601, 616), arrived: 21}),
			},
			wantSeatedBlocks: 10,
		},
		{
			name: "new_thread_never_takes_its_own_sessions_seats",
			steps: append(quantumDone[:4:4], pick(4, "",
				queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(601, 640), arrived: 4})),
			wantSeatedBlocks: 90,
		},
		{
			name: "idle_thread_of_its_own_session_may_go_for_a_new_thread",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(30, "A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(601, 640), arrived: 30}),
			},
			wantSeatedBlocks: 10,
		},
		{
			name: "younger_new_thread_waits_behind_the_oldest",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 320), 0)),
				pick(2, "", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub1", tokens: tokenRange(601, 680), arrived: 1},
					queuedRequest{id: "A-sub2", agent: "A", thread: "A-sub2", tokens: tokenRange(801, 816), arrived: 2}),
			},
			wantSeatedBlocks: 80,
		},
		{
			name: "growth_puts_a_pod_over_budget",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "A2", queued("A2", "A", tokenRange(1, 200), 2)), ended(3, "A2"),
				pick(4, "B1", queued("B1", "B", tokenRange(301, 460), 4)),
				{at: 5, ended: "B1", outputTokens: 40},
				pick(6, ""),
			},
			wantSeatedBlocks: 40,
		},
		{
			name:   "on_a_tie_the_session_seated_longer_goes",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), ended(3, "B1"),
				pick(4, "W1", queued("W1", "W", waiter, 4)),
			},
			wantSeatedBlocks: 50,
		},
		{
			name: "rotated_session_leaves_as_a_whole",
			steps: []trafficStep{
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
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)), ended(1, "A1"),
				pick(2, "W1", queued("W1", "W", waiter, 2)), ended(3, "W1"),
				pick(4, "A2", queued("A2", "A", big, 4)),
				pick(5, "", queued("X1", "X", tokenRange(601, 640), 5)),
			},
			wantSeatedBlocks: 90,
		},
		{
			name:   "session_with_the_most_completed_requests_goes_first",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), ended(3, "B1"),
				pick(4, "B2", queued("B2", "B", tokenRange(301, 460), 4)), ended(5, "B2"),
				pick(6, "W1", queued("W1", "W", waiter, 6)),
			},
			wantSeatedBlocks: 60,
		},
		{
			name:   "over_budget_pod_gives_up_the_session_with_the_most_completed_requests_mid_quantum",
			params: `"quantum":8`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), ended(1, "A1"),
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), ended(3, "B1"),
				pick(4, "B2", queued("B2", "B", tokenRange(301, 460), 4)),
				{at: 5, ended: "B2", outputTokens: 40},
				pick(6, ""),
			},
			wantSeatedBlocks: 50,
		},
		{
			name:   "over_budget_pod_keeps_its_only_session",
			params: `"quantum":8`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)),
				pick(1, "A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(301, 460), arrived: 1}),
				{at: 2, ended: "A-sub1", outputTokens: 40},
				pick(3, ""),
			},
			wantSeatedBlocks: 90,
		},
		{
			// S's threads A and B cannot share a pod. Pod p1 leaves, so A's
			// request heads S's queue and fits nowhere, with B's waiting behind
			// it; B's seat goes once B has been quiet for the idle time.
			name:   "own_thread_with_requests_behind_the_head_counts_as_idle",
			params: `"cpuTierSpaceTokens":4000,"cpuTierSpaceFraction":0.8,"quantum":8`,
			pods:   2,
			steps: []trafficStep{
				pick(0, "A0", queuedRequest{id: "A0", agent: "S", thread: "A", tokens: tokenRange(1, 2000)}),
				pick(1, "B0", queuedRequest{id: "B0", agent: "S", thread: "B", tokens: tokenRange(100001, 102000), arrived: 1}),
				ended(3, "A0"), ended(3, "B0"),
				{at: 5, arrives: &queuedRequest{id: "A1", agent: "S", thread: "A", tokens: tokenRange(1, 2004), arrived: 5}},
				{at: 6, arrives: &queuedRequest{id: "B1", agent: "S", thread: "B", tokens: tokenRange(100001, 102004), arrived: 6}},
				{at: 7, removePod: "p1"},
				pick(8, "", queuedRequest{id: "A1", agent: "S", thread: "A", tokens: tokenRange(1, 2004), arrived: 5},
					queued("W0", "W", tokenRange(200001, 200400), 8)),
				pick(30, "W0", queuedRequest{id: "A1", agent: "S", thread: "A", tokens: tokenRange(1, 2004), arrived: 5},
					queued("W0", "W", tokenRange(200001, 200400), 8)),
				pick(31, "A1", queuedRequest{id: "A1", agent: "S", thread: "A", tokens: tokenRange(1, 2004), arrived: 5}),
			},
			wantSeatedBlocks: 601,
		},
		{
			name: "waiting_session_claims_the_pod_it_is_least_short_on",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 620), 1)), ended(2, "B1"),
				pick(3, "B2", queued("B2", "B", tokenRange(301, 620), 3)), ended(4, "B2"),
				pick(5, "W1", queued("W1", "W", tokenRange(701, 780), 5)),
			},
			wantSeatedBlocks: 110,
		},
		{
			name: "seats_are_given_up_only_on_the_claimed_pod",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 660), 1)), ended(2, "B1"),
				pick(3, "B2", queued("B2", "B", tokenRange(301, 660), 3)), ended(4, "B2"),
				pick(5, "", queued("W1", "W", waiter, 5)),
			},
			wantSeatedBlocks: 180,
		},
		{
			name: "claim_is_kept_when_another_pod_becomes_less_short",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 320), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 640), 1)),
				pick(2, "", queued("W1", "W", tokenRange(701, 780), 2)),
				{at: 3, ended: "A1", outputTokens: 40}, ended(4, "B1"),
				pick(5, "B2", queued("W1", "W", tokenRange(701, 780), 2), queued("B2", "B", tokenRange(301, 640), 5)), ended(6, "B2"),
				pick(7, "", queued("W1", "W", tokenRange(701, 780), 2)),
			},
			wantSeatedBlocks: 165,
		},
		{
			name: "waiting_session_behind_a_claim_is_seated_on_another_pod",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 540), 1)),
				pick(2, "X1", queued("W1", "W", tokenRange(701, 900), 2), queued("X1", "X", tokenRange(1001, 1120), 2)),
			},
			wantSeatedBlocks: 140,
		},
		{
			name: "claimed_pod_takes_no_other_thread",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 640), 1)),
				pick(2, "", queued("W1", "W", tokenRange(701, 900), 2), queued("X1", "X", tokenRange(1001, 1120), 2)),
			},
			wantSeatedBlocks: 135,
		},
		{
			// On p1, X's next request is the candidate and its write evicts Y's
			// oldest blocks. Y has completed its quantum of 2 (Y1 and Yb1), so
			// it is protected only while no session waits; W waits, claiming p2,
			// where V is within its quantum.
			name:             "quantum_done_session_is_not_protected_while_a_session_waits",
			params:           `"cpuTierSpaceFraction":1`,
			pods:             2,
			steps:            append(protectTraffic[:15:15], pick(5, "X2", x2, y2, queued("W1", "W", tokenRange(7001, 7048), 5))),
			wantSeatedBlocks: 206,
		},
		{
			name:             "quantum_done_session_is_protected_while_nobody_waits",
			params:           `"cpuTierSpaceFraction":1`,
			pods:             2,
			steps:            append(protectTraffic[:15:15], pick(5, "Y2", x2, y2)),
			wantSeatedBlocks: 188,
		},
		{
			// p1 holds X (600 blocks), p2 holds Y (500) and S (200), on 800-block
			// budgets. W claims p1; S's new thread T, ahead of W, still fits there.
			name:   "claim_does_not_close_its_pod_to_threads_ahead_of_its_claimer",
			params: `"cpuTierSpaceTokens":4000,"cpuTierSpaceFraction":0.8`,
			pods:   2,
			steps: append(claimTraffic[:10:10],
				pick(4, "T0", queued("W0", "W", tokenRange(300001, 301600), 3),
					queuedRequest{id: "T0", agent: "S", thread: "T", tokens: tokenRange(400001, 400600), arrived: 4})),
			wantSeatedBlocks: 1450,
		},
		{
			name:   "claim_taken_by_a_thread_ahead_moves_to_another_pod",
			params: `"cpuTierSpaceTokens":4000,"cpuTierSpaceFraction":0.8`,
			pods:   2,
			steps: append(claimTraffic[:10:10],
				pick(4, "", queued("W0", "W", tokenRange(300001, 301600), 3),
					queuedRequest{id: "T0", agent: "S", thread: "T", tokens: tokenRange(400001, 401000), arrived: 4})),
			wantSeatedBlocks: 1300,
			check: func(t *testing.T, g *GroupScheduler) {
				require.Equal(t, g.pods[podID("p1")], g.claims[g.sessions["S"].threads["T"]], "T's claim")
				require.Equal(t, g.pods[podID("p2")], g.claims[g.sessions["W"].threads["W"]], "W's claim")
			},
		},
		{
			name: "abandoned_waiter_releases_its_claim",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(2, "", queued("W1", "W", waiter, 2)),
				{at: 3, abandoned: "W1"},
				pick(4, "X1", queued("X1", "X", tokenRange(601, 616), 4)),
			},
			wantSeatedBlocks: 94,
			check:            func(t *testing.T, g *GroupScheduler) { require.Empty(t, g.claims) },
		},
		{
			name: "pod_reopens_once_its_claimer_is_seated",
			steps: append(quantumDone[:4:4],
				pick(4, "W1", queued("W1", "W", waiter, 4), queued("X1", "X", tokenRange(601, 616), 4))),
			wantSeatedBlocks: 14,
		},
		{
			name: "removed_pod_drops_its_claim",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", big, 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 660), 1)),
				pick(2, "", queued("W1", "W", waiter, 2)),
				{at: 3, removePod: "p1"},
			},
			wantSeatedBlocks: 90,
			check:            func(t *testing.T, g *GroupScheduler) { require.Empty(t, g.claims) },
		},
		{
			name: "session_of_a_removed_pod_rejoins_at_the_removal",
			pods: 2,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick(1, "B1", queued("B1", "B", tokenRange(301, 316), 1)),
				ended(2, "A1"), ended(2, "B1"),
				{at: 10, removePod: "p1"},
				pick(11, "Y1", queued("A2", "A", tokenRange(1, 200), 5), queued("Y1", "Y", tokenRange(601, 800), 8)),
			},
			wantSeatedBlocks: 54,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := []string{`"blockSizeTokens":4`, `"cpuTierSpaceTokens":400`, `"cpuTierSpaceFraction":0.95`, `"gpuSpaceTokens":40000`, `"quantum":2`}
			if tt.params != "" {
				params = append(params, tt.params)
			}
			g := newTestScheduler(t, "{"+strings.Join(params, ",")+"}")
			eps := map[string]*fwkdl.ModelServer{}
			for _, name := range []string{"p1", "p2"}[:max(tt.pods, 1)] {
				eps[name] = newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps[name]}))
			}
			newTestTraffic(t, g).run(tt.steps, eps)
			seated := 0
			for _, p := range g.pods {
				seated += p.seatedSpace.numBlocksUsed()
			}
			require.Equal(t, tt.wantSeatedBlocks, seated)
			if tt.check != nil {
				tt.check(t, g)
			}
		})
	}
}
