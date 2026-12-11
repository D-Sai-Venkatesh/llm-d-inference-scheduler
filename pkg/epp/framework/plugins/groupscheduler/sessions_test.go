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
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// lifecycleStep is one hook call: PreRequest when sentTo names a pod,
// otherwise a ResponseBody call.
type lifecycleStep struct {
	request      string
	agent        string
	thread       string
	untracked    bool
	sentTo       string
	endOfStream  bool
	outputTokens int
}

// newTestRequest returns a request of agent/thread that went through
// RequestHeader. With tokens it carries them and gets prompt blocks, so the
// group tracks it; without, it is not tracked.
func newTestRequest(t *testing.T, g *GroupScheduler, id, agent, thread string, tokens []uint32) *fwksched.InferenceRequest {
	t.Helper()
	return newTestCall(t, g, queuedRequest{id: id, agent: agent, thread: thread, tokens: tokens})
}

// newTestCall returns the request h that went through RequestHeader, with the
// headers a coordinator sets on a call of its kind, and its turn as its
// x-request-id, or its id when it has no turn.
func newTestCall(t *testing.T, g *GroupScheduler, h queuedRequest) *fwksched.InferenceRequest {
	t.Helper()
	turn := h.turn
	if turn == "" {
		turn = h.id
	}
	headers := map[string]string{reqcommon.RequestIDHeaderKey: turn}
	switch h.call {
	case probeCall:
		headers[reqcommon.EPPProfileHeaderKey] = routing.StageDecode
		headers[routing.PreferHeader] = routing.PreferIfAvailable
	case prefillCall:
		headers[reqcommon.EPPProfileHeaderKey] = routing.StagePrefill
	case encodeCall:
		headers[reqcommon.EPPProfileHeaderKey] = routing.StageEncode
	}
	r := &fwksched.InferenceRequest{RequestID: h.id, Headers: headers, Body: &fwkrequest.InferenceRequestBody{}}
	if h.agent != "" {
		r.PutAttribute(agentidentity.AgentIdentityKey, h.agent)
		r.PutAttribute(agentidentity.ThreadIDKey, h.thread)
	}
	if h.tokens != nil {
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{h.tokens})
	}
	require.NoError(t, g.RequestHeader(t.Context(), r))
	return r
}

func sentToPod(name string) *fwksched.SchedulingResult {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}}, nil, nil)
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}
}

// TestRequestLifecycle sends each request through Pick, then PreRequest to the
// named pod, on pods whose spaces never hold a request back.
func TestRequestLifecycle(t *testing.T) {
	sent := func(request, agent, thread, pod string) lifecycleStep {
		return lifecycleStep{request: request, agent: agent, thread: thread, sentTo: pod}
	}
	ended := func(request string, outputTokens int) lifecycleStep {
		return lifecycleStep{request: request, endOfStream: true, outputTokens: outputTokens}
	}
	tests := []struct {
		name             string
		steps            []lifecycleStep
		wantRunning      map[string]string
		wantLastResponse map[string]int
	}{
		{
			name:             "ended_request_sets_last_response",
			steps:            []lifecycleStep{sent("r1", "A", "A", "p1"), ended("r1", 300)},
			wantLastResponse: map[string]int{"A/A": 300},
		},
		{
			name:             "non_final_call_keeps_request_running",
			steps:            []lifecycleStep{sent("r1", "A", "A", "p1"), {request: "r1"}},
			wantRunning:      map[string]string{"r1": "p1"},
			wantLastResponse: map[string]int{"A/A": 0},
		},
		{
			name:             "request_without_agent_id_is_its_own_session",
			steps:            []lifecycleStep{sent("r1", "", "", "p1")},
			wantRunning:      map[string]string{"r1": "p1"},
			wantLastResponse: map[string]int{"r1/r1": 0},
		},
		{
			name:  "end_of_unknown_request_is_ignored",
			steps: []lifecycleStep{ended("r9", 100)},
		},
		{
			name:  "request_without_tokens_is_not_tracked",
			steps: []lifecycleStep{{request: "r1", agent: "A", thread: "A", untracked: true, sentTo: "p1"}, ended("r1", 300)},
		},
		{
			name:             "request_sent_off_its_seat_runs_where_it_was_sent",
			steps:            []lifecycleStep{sent("r1", "A", "A", "p1"), sent("r2", "A", "A-sub1", "p2"), ended("r1", 50)},
			wantRunning:      map[string]string{"r2": "p2"},
			wantLastResponse: map[string]int{"A/A": 50, "A/A-sub1": 0},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"cpuTierSpaceTokens":40000,"gpuSpaceTokens":40000}`)
			for _, name := range []string{"p1", "p2"} {
				ep := newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			}
			tr := newTestTraffic(t, g)
			for i, s := range tt.steps {
				if s.sentTo != "" {
					tokens := []uint32{1, 2, 3}
					if s.untracked {
						tokens = nil
					}
					head := queuedRequest{id: s.request, agent: s.agent, thread: s.thread, tokens: tokens, arrived: i}
					require.Equal(t, s.request, tr.pick(head), "step %d", i)
					tr.sendTo(s.request, s.sentTo)
					continue
				}
				tr.respond(s.request, s.endOfStream, s.outputTokens)
			}
			var gotRunning map[string]string
			for id, r := range g.runningRequests {
				if gotRunning == nil {
					gotRunning = map[string]string{}
				}
				gotRunning[id] = r.pod.endpoint.GetMetadata().ID.Name
			}
			var gotLastResponse map[string]int
			for agent, s := range g.sessions {
				for id, th := range s.threads {
					if gotLastResponse == nil {
						gotLastResponse = map[string]int{}
					}
					gotLastResponse[agent+"/"+id] = th.lastResponseTokens
				}
			}
			require.Equal(t, tt.wantRunning, gotRunning, "running requests")
			require.Equal(t, tt.wantLastResponse, gotLastResponse, "last response tokens")
		})
	}
}

// TestRequestWithoutIdentity checks that a request with neither an agent id
// nor an x-request-id header goes untracked, so Pick treats it as any request
// it does not track instead of waiting for a record it never gets.
func TestRequestWithoutIdentity(t *testing.T) {
	g := newTestScheduler(t, "")
	r := &fwksched.InferenceRequest{RequestID: "r1", Headers: map[string]string{},
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}})}}
	require.NoError(t, g.RequestHeader(t.Context(), r))
	_, tracked := fwksched.ReadRequestAttribute[trackedCall](r, trackedCallKey)
	require.False(t, tracked)
	require.Empty(t, g.waitingRequests)
}
