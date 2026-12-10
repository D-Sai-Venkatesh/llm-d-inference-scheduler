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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// queuedRequest is the head of one flow-control queue: a request of
// agent/thread that arrived at second arrived. Without tokens it is not
// tracked.
type queuedRequest struct {
	id      string
	agent   string
	thread  string
	tokens  []uint32
	arrived int
}

// admissionStep runs Pick over heads and expects the queue of want, or none
// when want is empty. With ended set it instead sends that request of
// agent/thread to the pod and ends it with outputTokens.
type admissionStep struct {
	heads        []queuedRequest
	want         string
	ended        string
	agent        string
	thread       string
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
			steps:            []admissionStep{pick("C1", queued("B1", "B", tokenRange(301, 316), 2), queued("C1", "C", tokenRange(401, 416), 1))},
			wantSeatedBlocks: 4,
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
				{ended: "A1", agent: "A", thread: "A", outputTokens: 40},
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
			name: "new_thread_of_an_admitted_session_is_seated_over_budget",
			steps: []admissionStep{
				pick("A1", queued("A1", "A", tokenRange(1, 360), 0)),
				pick("A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(501, 540), arrived: 1}),
			},
			wantSeatedBlocks: 100,
		},
		{
			name:  "nothing_queued",
			steps: []admissionStep{pick("")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"gpuSpaceTokens":40000}`)
			ep := newTestEndpoint("p1", bylabel.RoleDecode, nil)
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			start := time.Now()
			for i, s := range tt.steps {
				if s.ended != "" {
					request := newTestRequest(t, g, s.ended, s.agent, s.thread, []uint32{1})
					require.NoError(t, g.PreRequest(t.Context(), request, sentToPod("p1")))
					response := &fwkrh.Response{EndOfStream: true}
					response.Usage.CompletionTokens = s.outputTokens
					g.ResponseBody(t.Context(), request, response, nil)
					continue
				}
				got := pickOnce(t, g, start, s.heads)
				require.Equal(t, s.want, got, "step %d", i)
			}
			require.Equal(t, tt.wantSeatedBlocks, g.pods[ep.GetMetadata().ID].seatedSpace.numBlocksUsed())
		})
	}
}

// pickOnce runs Pick over a band whose queue heads are the given requests, each
// arrived at second arrived after start, and returns the id of the request
// whose queue Pick chose, or "" when it chose none.
func pickOnce(t *testing.T, g *GroupScheduler, start time.Time, heads []queuedRequest) string {
	t.Helper()
	queues := make([]flowcontrol.FlowQueueAccessor, 0, len(heads))
	for _, h := range heads {
		request := newTestRequest(t, g, h.id, h.agent, h.thread, h.tokens)
		queues = append(queues, &mocks.MockFlowQueueAccessor{
			LenV: 1,
			PeekV: &mocks.MockQueueItemAccessor{
				EnqueueTimeV:     start.Add(time.Duration(h.arrived) * time.Second),
				OriginalRequestV: &mocks.MockFlowControlRequest{InferenceRequestV: request},
			},
		})
	}
	band := &mocks.MockPriorityBandAccessor{IterateQueuesFunc: func(callback func(flowcontrol.FlowQueueAccessor) bool) {
		for _, q := range queues {
			if !callback(q) {
				return
			}
		}
	}}
	picked, err := g.Pick(t.Context(), band)
	require.NoError(t, err)
	for i, q := range queues {
		if q == picked {
			return heads[i].id
		}
	}
	return ""
}
