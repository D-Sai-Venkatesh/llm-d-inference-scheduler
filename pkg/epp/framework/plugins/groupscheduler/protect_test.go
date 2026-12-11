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

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// protectSetup is one pod with 4-token blocks and a 100-block cache, a quantum
// of 2, holding X's 30 blocks, then Y's 40, then Z's 25, the oldest first: 5
// blocks are free. X was served longest ago, so its next request is the
// candidate; Y's next request comes second.
type protectSetup struct {
	g    *GroupScheduler
	p    *pod
	head func(id string, tokens []uint32, completed int) *queueHead
	add  func(tokens []uint32)
}

var (
	x1, y1, z1 = tokenRange(1, 120), tokenRange(1001, 1160), tokenRange(2001, 2100)
)

func newProtectSetup(t *testing.T, metrics *fwkdl.Metrics, params string) protectSetup {
	g := newTestScheduler(t, params)
	ep := newTestEndpoint("p1", bylabel.RoleDecode, metrics)
	require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	p := g.pods[ep.GetMetadata().ID]
	blocks := func(tokens []uint32) promptBlocks {
		call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "b", "", "", tokens), trackedCallKey)
		require.True(t, ok)
		return call.blocks
	}
	s := protectSetup{g: g, p: p, add: func(tokens []uint32) { g.addToCache(p, blocks(tokens).prompts) }}
	s.head = func(id string, tokens []uint32, completed int) *queueHead {
		return &queueHead{requestID: id, trackedCall: trackedCall{blocks: blocks(tokens)},
			session: &session{numCompletedRequestsSinceSeated: completed}}
	}
	for _, tokens := range [][]uint32{x1, y1, z1} {
		s.add(tokens)
	}
	return s
}

// TestProtectFirst chooses between X's and Y's next requests, and Z's when a
// row has one.
func TestProtectFirst(t *testing.T) {
	tests := []struct {
		name       string
		x, y, z    []uint32
		yCompleted int
		anyWaiting bool
		want       string
	}{
		{name: "request_at_risk_from_the_candidates_write_goes_first", x: tokenRange(1, 200), y: tokenRange(1001, 1168), want: "Y"},
		{name: "candidate_goes_when_its_write_fits_in_the_free_room", x: tokenRange(1, 128), y: y1, want: "X"},
		{name: "protection_that_costs_more_than_it_saves_is_declined", x: tokenRange(1, 200), y: tokenRange(1001, 1260), want: "X"},
		{name: "protection_that_saves_as_much_as_it_costs_is_declined", x: tokenRange(1, 200), y: tokenRange(1001, 1240), want: "X"},
		{name: "quantum_done_request_is_not_protected_while_a_session_waits", x: tokenRange(1, 200), y: tokenRange(1001, 1168), yCompleted: 2, anyWaiting: true, want: "X"},
		{name: "quantum_done_request_is_protected_while_no_session_waits", x: tokenRange(1, 200), y: tokenRange(1001, 1168), yCompleted: 2, want: "Y"},
		{name: "request_within_its_quantum_is_protected_while_a_session_waits", x: tokenRange(1, 200), y: tokenRange(1001, 1168), yCompleted: 1, anyWaiting: true, want: "Y"},
		// X's write evicts Y's 40 blocks and Z's oldest 10; Y's would evict X's
		// 30 and the same 10 of Z's, which X's write evicts anyway: they cost
		// nothing, so 40 saved beat 30 lost.
		{name: "blocks_the_candidates_write_evicts_anyway_cost_nothing", x: tokenRange(1, 340), y: tokenRange(1001, 1340), z: z1, want: "Y"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newProtectSetup(t, nil, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"quantum":2}`)
			heads := []*queueHead{s.head("X", tt.x, 0), s.head("Y", tt.y, tt.yCompleted)}
			if tt.z != nil {
				heads = append(heads, s.head("Z", tt.z, 0))
			}
			require.Equal(t, tt.want, s.g.chooseOnPod(s.p, heads, tt.anyWaiting).requestID)
		})
	}
}

// TestProtectMemo checks that a pod's last choice is reused only while what it
// depends on is unchanged. Y is first chosen, then each change makes X right.
func TestProtectMemo(t *testing.T) {
	tests := []struct {
		name                        string
		yCompleted                  int
		waitingBefore, waitingAfter bool
		// change returns the waiting requests for the second choice.
		change func(t *testing.T, s protectSetup, heads []*queueHead) []*queueHead
	}{
		{name: "request_sent_to_the_pod_refreshes_ys_blocks", change: func(t *testing.T, s protectSetup, heads []*queueHead) []*queueHead {
			require.NoError(t, s.g.PreRequest(t.Context(), newTestRequest(t, s.g, "u", "U", "U", y1), sentToPod("p1")))
			return heads
		}},
		{name: "pod_reports_a_larger_tier", change: func(t *testing.T, s protectSetup, heads []*queueHead) []*queueHead {
			ep := newTestEndpoint("p1", bylabel.RoleDecode, &fwkdl.Metrics{KvCacheMaxTokenCapacity: 800})
			require.NoError(t, s.g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			return heads
		}},
		{name: "a_session_starts_waiting", yCompleted: 2, waitingAfter: true},
		{name: "ys_session_completes_its_quantum", yCompleted: 1, waitingBefore: true, waitingAfter: true,
			change: func(t *testing.T, s protectSetup, heads []*queueHead) []*queueHead {
				heads[1].session.numCompletedRequestsSinceSeated = 2
				return heads
			}},
		{name: "ys_request_leaves", change: func(t *testing.T, s protectSetup, heads []*queueHead) []*queueHead {
			return heads[:1]
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newProtectSetup(t, &fwkdl.Metrics{KvCacheMaxTokenCapacity: 400}, `{"blockSizeTokens":4,"quantum":2}`)
			heads := []*queueHead{s.head("X", tokenRange(1, 200), 0), s.head("Y", tokenRange(1001, 1168), tt.yCompleted)}
			require.Equal(t, "Y", s.g.chooseOnPod(s.p, heads, tt.waitingBefore).requestID)
			require.Equal(t, "Y", s.g.chooseOnPod(s.p, heads, tt.waitingBefore).requestID, "unchanged")
			if tt.change != nil {
				heads = tt.change(t, s, heads)
			}
			require.Equal(t, "X", s.g.chooseOnPod(s.p, heads, tt.waitingAfter).requestID, "after the change")
		})
	}
}
