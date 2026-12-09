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
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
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
	r := &fwksched.InferenceRequest{
		RequestID: id,
		Headers:   map[string]string{reqcommon.RequestIDHeaderKey: id},
		Body:      &fwkrequest.InferenceRequestBody{},
	}
	if agent != "" {
		r.PutAttribute(agentidentity.AgentIdentityKey, agent)
		r.PutAttribute(agentidentity.ThreadIDKey, thread)
	}
	if tokens != nil {
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens})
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
			wantRunning:      map[string]string{"r1": "default/p1"},
			wantLastResponse: map[string]int{"A/A": 0},
		},
		{
			name:             "request_without_agent_id_is_its_own_session",
			steps:            []lifecycleStep{sent("r1", "", "", "p1")},
			wantRunning:      map[string]string{"r1": "default/p1"},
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
			name:             "two_threads_of_one_session",
			steps:            []lifecycleStep{sent("r1", "A", "A", "p1"), sent("r2", "A", "A-sub1", "p2"), ended("r2", 50)},
			wantRunning:      map[string]string{"r1": "default/p1"},
			wantLastResponse: map[string]int{"A/A": 0, "A/A-sub1": 50},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, "")
			for _, s := range tt.steps {
				tokens := []uint32{1, 2, 3}
				if s.untracked {
					tokens = nil
				}
				request := newTestRequest(t, g, s.request, s.agent, s.thread, tokens)
				if s.sentTo != "" {
					require.NoError(t, g.PreRequest(t.Context(), request, sentToPod(s.sentTo)))
					continue
				}
				response := &fwkrh.Response{EndOfStream: s.endOfStream}
				response.Usage.CompletionTokens = s.outputTokens
				g.ResponseBody(t.Context(), request, response, nil)
			}
			var gotRunning map[string]string
			for id, r := range g.runningRequests {
				if gotRunning == nil {
					gotRunning = map[string]string{}
				}
				gotRunning[id] = r.pod.String()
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
