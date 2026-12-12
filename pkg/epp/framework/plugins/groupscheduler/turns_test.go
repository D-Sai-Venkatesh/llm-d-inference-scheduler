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
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// TestTurns plays the calls a coordinator makes for disaggregated turns, with
// 4-token blocks, a seat budget that never holds a session back, an idle time
// of 20 s, and on one pod, p1, a GPU budget of 20 blocks: a 12-block prompt
// fits beside a 4-block one, but not beside another 12-block one.
// TestLastGrowth checks by how much a thread's next prompt is expected to
// grow: as much as its last prompt grew over the one before, that one's
// response and what the client added, measured when the prompt is dispatched
// after a response.
func TestLastGrowth(t *testing.T) {
	req := func(id string, tokens []uint32, at int) queuedRequest {
		return queuedRequest{id: id, agent: "A", thread: "A", tokens: tokens, arrived: at}
	}
	tests := []struct {
		name       string
		steps      []trafficStep
		wantGrowth int
	}{
		{
			name: "next_prompt_grows_by_the_response_and_what_was_added",
			steps: []trafficStep{
				{at: 0, heads: []queuedRequest{req("A1", tokenRange(1, 48), 0)}, want: "A1"},
				{at: 0, sent: "A1", sentTo: "p1"}, {at: 1, ended: "A1", outputTokens: 8},
				{at: 2, heads: []queuedRequest{req("A2", tokenRange(1, 96), 2)}, want: "A2"},
			},
			wantGrowth: 96 - 48,
		},
		{
			name: "shorter_next_prompt_grows_by_nothing",
			steps: []trafficStep{
				{at: 0, heads: []queuedRequest{req("A1", tokenRange(1, 48), 0)}, want: "A1"},
				{at: 0, sent: "A1", sentTo: "p1"}, {at: 1, ended: "A1", outputTokens: 8},
				{at: 2, heads: []queuedRequest{req("A2", tokenRange(1, 20), 2)}, want: "A2"},
			},
		},
		{
			name: "prompt_without_a_response_since_the_last_measures_nothing",
			steps: []trafficStep{
				{at: 0, heads: []queuedRequest{req("A1", tokenRange(1, 48), 0)}, want: "A1"},
				{at: 0, sent: "A1", sentTo: "p1"},
				{at: 1, heads: []queuedRequest{req("A2", tokenRange(1, 96), 1)}, want: "A2"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":4000,"gpuSpaceTokens":1000}`)
			eps := map[string]*fwkdl.ModelServer{"p1": newTestEndpoint("p1", bylabel.RoleDecode, nil)}
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps["p1"]}))
			newTestTraffic(t, g).run(tt.steps, eps)
			require.Equal(t, tt.wantGrowth, g.sessions["A"].threads["A"].lastGrowthTokens)
		})
	}
}

func TestTurns(t *testing.T) {
	a, b := tokenRange(1, 48), tokenRange(1001, 1048)
	small := func(n uint32) []uint32 { return tokenRange(n*1000, n*1000+15) }
	call := func(kind callKind, id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived, turn: agent + "-turn", call: kind}
	}
	pick := func(at int, want string, heads ...queuedRequest) trafficStep {
		return trafficStep{at: at, heads: heads, want: want}
	}
	probeB := call(probeCall, "B-probe", "B", b, 1)
	prefillA := call(prefillCall, "A-prefill", "A", nil, 1)
	decodeA := call(decodeCall, "A-decode", "A", nil, 2)
	refusedProbeA := []trafficStep{
		pick(0, "A-probe", call(probeCall, "A-probe", "A", a, 0)),
		{at: 0, sent: "A-probe", sentTo: "p1"},
		{at: 0, abandoned: "A-probe"},
	}
	with := func(steps ...trafficStep) []trafficStep {
		return append(append([]trafficStep{}, refusedProbeA...), steps...)
	}
	tests := []struct {
		name  string
		steps []trafficStep
		check func(t *testing.T, g *GroupScheduler)
	}{
		{
			name:  "refused_probe_keeps_its_space_for_its_decode",
			steps: with(pick(1, "", probeB)),
		},
		{
			name: "probe_refused_before_its_pod_is_chosen_gives_its_space_back",
			steps: []trafficStep{
				pick(0, "A-probe", call(probeCall, "A-probe", "A", a, 0)), {at: 0, abandoned: "A-probe"},
				pick(1, "B-probe", probeB),
			},
		},
		{
			name: "prefill_and_decode_of_a_held_turn_go_first_and_the_decode_takes_the_held_space",
			steps: with(
				pick(1, "A-prefill", queuedRequest{id: "U", agent: "U", arrived: 0}, probeB, prefillA),
				trafficStep{at: 2, ended: "A-prefill", outputTokens: 1},
				pick(2, "A-decode", probeB, decodeA),
				pick(3, "C-probe", call(probeCall, "C-probe", "C", small(3), 3)),
				trafficStep{at: 4, ended: "A-decode", outputTokens: 30},
				pick(4, "B-probe", probeB),
			),
			check: func(t *testing.T, g *GroupScheduler) {
				require.Empty(t, g.heldTurns)
				require.Equal(t, 12+4+12, g.pods[podID("p1")].seatedSpace.numBlocksUsed())
			},
		},
		{
			name: "prefill_takes_no_gpu_space",
			steps: with(
				pick(1, "A-prefill", prefillA), trafficStep{at: 1, sent: "A-prefill", sentTo: "p1"},
				pick(2, "C-probe", call(probeCall, "C-probe", "C", small(3), 2)),
			),
			check: func(t *testing.T, g *GroupScheduler) {
				require.Equal(t, 2, g.pods[podID("p1")].numRunningRequests, "the hold and C-probe")
			},
		},
		{
			name:  "hold_expires_after_the_idle_time_with_no_call_in_flight",
			steps: with(pick(19, "", probeB), pick(20, "B-probe", probeB)),
		},
		{
			name: "hold_does_not_expire_while_a_call_of_its_turn_runs",
			steps: with(
				pick(1, "A-prefill", prefillA), trafficStep{at: 1, sent: "A-prefill", sentTo: "prefill1"}, pick(30, "", probeB),
				trafficStep{at: 31, ended: "A-prefill"}, pick(50, "", probeB), pick(51, "B-probe", probeB),
			),
		},
		{
			name: "held_decode_dispatched_in_place_of_the_chosen_head_takes_over_its_hold",
			steps: with(
				trafficStep{at: 2, arrives: &decodeA}, trafficStep{at: 2, reserved: "A-decode"},
				trafficStep{at: 2, sent: "A-decode", sentTo: "p1"},
				trafficStep{at: 3, ended: "A-decode"}, pick(3, "B-probe", probeB),
			),
			check: func(t *testing.T, g *GroupScheduler) { require.Empty(t, g.heldTurns) },
		},
		{
			name:  "call_joining_a_held_turn_takes_its_probes_blocks",
			steps: with(trafficStep{at: 2, arrives: &decodeA}),
			check: func(t *testing.T, g *GroupScheduler) {
				blocks := g.waitingRequests["A-decode"].call.blocks
				require.Equal(t, []int{48}, blocks.promptTokens)
				require.Len(t, blocks.prompts[0], 12)
			},
		},
		{
			name: "call_of_another_thread_does_not_join_a_held_turn",
			steps: with(pick(1, "", queuedRequest{id: "B-decode", agent: "B", thread: "B", tokens: b,
				arrived: 1, turn: "A-turn", call: decodeCall})),
			check: func(t *testing.T, g *GroupScheduler) { require.NotNil(t, g.heldTurns["A-turn"]) },
		},
		{
			name:  "abandoned_prefill_ends_its_turn",
			steps: with(pick(1, "A-prefill", prefillA), trafficStep{at: 2, abandoned: "A-prefill"}, pick(2, "B-probe", probeB)),
		},
		{
			name: "encode_call_and_prefill_call_without_held_turn_go_untracked",
			steps: []trafficStep{
				pick(0, "A-probe", call(probeCall, "A-probe", "A", a, 0)),
				pick(1, "E", probeB, call(encodeCall, "E", "E", tokenRange(3001, 3048), 0)),
				pick(2, "P", probeB, call(prefillCall, "P", "P", tokenRange(4001, 4048), 0)),
			},
		},
		{
			name:  "decode_of_a_held_turn_goes_without_a_seat",
			steps: with(trafficStep{at: 1, removePod: "p1"}, pick(2, "A-decode", decodeA)),
		},
		{
			name: "prefill_does_not_count_as_serving_its_session",
			steps: with(
				pick(1, "B-1", call(probeCall, "B-1", "B", small(3), 1)), trafficStep{at: 1, ended: "B-1"},
				pick(2, "A-prefill", prefillA),
				pick(3, "A-sub",
					queuedRequest{id: "A-sub", agent: "A", thread: "A-sub", tokens: small(4), arrived: 3, call: probeCall},
					call(probeCall, "B-2", "B", small(5), 3)),
			),
		},
		{
			name:  "prefill_completion_counts_nothing",
			steps: with(pick(1, "A-prefill", prefillA), trafficStep{at: 2, ended: "A-prefill", outputTokens: 1}),
			check: func(t *testing.T, g *GroupScheduler) {
				require.Equal(t, 0, g.sessions["A"].numCompletedRequestsSinceSeated)
				require.Equal(t, 0, g.sessions["A"].threads["A"].lastResponseTokens)
			},
		},
		{
			name: "served_probe_completes_its_turn",
			steps: []trafficStep{
				pick(0, "A-probe", call(probeCall, "A-probe", "A", a, 0)),
				{at: 0, sent: "A-probe", sentTo: "p1"}, {at: 1, ended: "A-probe", outputTokens: 30},
			},
			check: func(t *testing.T, g *GroupScheduler) {
				require.Equal(t, 1, g.sessions["A"].numCompletedRequestsSinceSeated)
				require.Equal(t, 30, g.sessions["A"].threads["A"].lastResponseTokens)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":4000,"gpuSpaceTokens":100}`)
			eps := map[string]*fwkdl.ModelServer{"p1": newTestEndpoint("p1", bylabel.RoleDecode, nil)}
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps["p1"]}))
			newTestTraffic(t, g).run(tt.steps, eps)
			if tt.check != nil {
				tt.check(t, g)
			}
		})
	}
}

func podID(name string) fwkdl.ID {
	return newTestEndpoint(name, "", nil).GetMetadata().ID
}

// TestQueueOrder orders two requests of one session's queue, a arriving after
// b.
func TestQueueOrder(t *testing.T) {
	tests := []struct {
		name                   string
		heldA, heldB           bool
		seatedA, seatedB       bool
		wantAFirst, wantBFirst bool
	}{
		{name: "call_of_a_held_turn_goes_first", heldA: true, wantAFirst: true},
		{name: "otherwise_first_come_first_served", wantBFirst: true},
		{name: "calls_of_held_turns_go_first_come_first_served", heldA: true, heldB: true, wantBFirst: true},
		{name: "request_of_a_thread_seated_on_arrival_goes_before_a_new_threads", seatedA: true, wantAFirst: true},
		{name: "call_of_a_held_turn_goes_before_a_seated_threads_request", heldA: true, seatedB: true, wantAFirst: true},
	}
	start := time.Unix(1_000_000, 0)
	item := func(held, seated bool, enqueued time.Time) *mocks.MockQueueItemAccessor {
		r := &fwksched.InferenceRequest{}
		r.PutAttribute(trackedCallKey, trackedCall{ofHeldTurn: held, seatedOnArrival: seated})
		return &mocks.MockQueueItemAccessor{EnqueueTimeV: enqueued, OriginalRequestV: &mocks.MockFlowControlRequest{InferenceRequestV: r}}
	}
	g := newTestScheduler(t, "")
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, b := item(tt.heldA, tt.seatedA, start.Add(time.Second)), item(tt.heldB, tt.seatedB, start)
			require.Equal(t, tt.wantAFirst, g.Less(a, b))
			require.Equal(t, tt.wantBFirst, g.Less(b, a))
		})
	}
}

// TestSeatedOnArrival checks what RequestHeader records about a request's
// thread: whether it had a seat when the request arrived.
func TestSeatedOnArrival(t *testing.T) {
	tests := []struct {
		name   string
		thread string
		want   bool
	}{
		{name: "request_of_a_seated_thread", thread: "A", want: true},
		{name: "request_of_a_new_thread", thread: "A-sub", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400}`)
			ep := newTestEndpoint("p1", bylabel.RoleDecode, nil)
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			_, seated := g.findOrCreateThread(newTestRequest(t, g, "A1", "A", "A", tokenRange(1, 16)))
			seated.seat = g.pods[ep.GetMetadata().ID]
			call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "r", "A", tt.thread, tokenRange(1, 16)), trackedCallKey)
			require.True(t, ok)
			require.Equal(t, tt.want, call.seatedOnArrival)
		})
	}
}
