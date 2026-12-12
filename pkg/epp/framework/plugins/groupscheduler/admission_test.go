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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// admissionStep runs Pick over heads and expects the queue of want, or none
// when want is empty. With ended set it instead sends that request to the pod
// and ends it with outputTokens.
type admissionStep struct {
	heads        []queuedRequest
	want         string
	ended        string
	outputTokens int
}

// TestAdmission runs on one pod with 4-token blocks and a 400-token CPU tier, a
// seat budget of 95 blocks, and a GPU space large enough never to hold a
// request back.
func TestAdmission(t *testing.T) {
	queued := func(id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived}
	}
	pick := func(want string, heads ...queuedRequest) admissionStep {
		return admissionStep{heads: heads, want: want}
	}
	tests := []struct {
		name  string
		steps []admissionStep
		// wantSeatedBlocks is the pod's seated space at the end.
		wantSeatedBlocks int
	}{
		{
			name: "older_waiting_session_that_does_not_fit_lets_admitted_ones_go",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 16), 0)),
				pick("A2", queued("B1", "B", tokenRange(301, 700), 1), queued("A2", "A", tokenRange(1, 20), 2)),
			},
			wantSeatedBlocks: 5,
		},
		{
			name:             "waiting_session_that_joined_first_is_admitted",
			steps:            []admissionStep{pick("C1", queued("B1", "B", tokenRange(301, 500), 2), queued("C1", "C", tokenRange(1001, 1200), 1))},
			wantSeatedBlocks: 50,
		},
		{
			name:             "waiting_sessions_that_fit_are_all_admitted_in_one_pass",
			steps:            []admissionStep{pick("C1", queued("B1", "B", tokenRange(301, 316), 2), queued("C1", "C", tokenRange(401, 416), 1))},
			wantSeatedBlocks: 8,
		},
		{
			name: "waiting_session_that_does_not_fit_holds_those_behind_it",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 300), 0)),
				pick("", queued("B1", "B", tokenRange(301, 400), 1), queued("C1", "C", tokenRange(401, 416), 2)),
			},
			wantSeatedBlocks: 75,
		},
		{
			name:             "empty_pod_takes_an_oversized_session",
			steps:            []admissionStep{pick("A1", queued("A1", "A", tokenRange(1, 800), 0))},
			wantSeatedBlocks: 200,
		},
		{
			name: "growth_counts_until_the_next_request_is_dispatched",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 280), 0)),
				{ended: "A1", outputTokens: 40},
				pick("", queued("B1", "B", tokenRange(301, 364), 1)),
				pick("A2", queued("B1", "B", tokenRange(301, 364), 1), queued("A2", "A", tokenRange(1, 280), 2)),
				pick("B1", queued("B1", "B", tokenRange(301, 364), 1)),
			},
			wantSeatedBlocks: 86,
		},
		{
			name: "request_without_tokens_goes_without_a_seat",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 380), 0)),
				pick("U1", queued("B1", "B", tokenRange(401, 416), 1), queued("U1", "U", nil, 2)),
			},
			wantSeatedBlocks: 95,
		},
		{
			name: "new_thread_of_an_admitted_session_waits_until_it_fits",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 360), 0)),
				pick("", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(501, 540), arrived: 1}),
			},
			wantSeatedBlocks: 90,
		},
		{
			name:  "nothing_queued",
			steps: []admissionStep{pick("")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"cpuTierSpaceFraction":0.95,"gpuSpaceTokens":40000}`)
			ep := newTestEndpoint("p1", bylabel.RoleDecode, nil)
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			tr := newTestTraffic(t, g)
			for i, s := range tt.steps {
				if s.ended != "" {
					tr.sendTo(s.ended, "p1")
					tr.respond(s.ended, true, s.outputTokens)
					continue
				}
				require.Equal(t, s.want, tr.pick(s.heads...), "step %d", i)
			}
			require.Equal(t, tt.wantSeatedBlocks, g.pods[ep.GetMetadata().ID].seatedSpace.numBlocksUsed())
		})
	}
}

// TestAdmissionOrder checks the order of the waiting sessions: those never
// seated first, then each by when it joined the admission queue.
func TestAdmissionOrder(t *testing.T) {
	at := func(s int) time.Time { return time.Unix(1_000_000+int64(s), 0) }
	// head is a waiting session's head request that arrived at second
	// arrived; a session seated before (seating > 0) lost its last seat at
	// second lost.
	head := func(seating uint64, arrived, lost int) *queueHead {
		s := &session{seatingNumber: seating}
		if lost > 0 {
			s.lostLastSeatAt = at(lost)
		}
		return &queueHead{session: s, enqueued: at(arrived)}
	}
	tests := []struct {
		name string
		a, b *queueHead
		want int
	}{
		{name: "newcomer_goes_before_a_returner_that_joined_earlier", a: head(0, 5, 0), b: head(3, 1, 2), want: -1},
		{name: "returner_goes_after_a_newcomer_that_joined_later", a: head(3, 1, 2), b: head(0, 5, 0), want: 1},
		{name: "newcomers_go_in_the_order_they_joined", a: head(0, 2, 0), b: head(0, 1, 0), want: 1},
		{name: "returners_go_in_the_order_they_lost_their_seats", a: head(1, 0, 4), b: head(2, 0, 3), want: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, beforeInAdmission(tt.a, tt.b))
		})
	}
}
