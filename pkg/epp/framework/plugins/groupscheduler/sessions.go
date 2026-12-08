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
	"context"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

// session is one agent conversation: the requests that carry one agent id.
type session struct {
	threads map[string]*thread
}

// thread is one stream of requests inside a session: the main conversation or
// one sub-agent.
type thread struct {
	// lastResponseTokens is the output length of the thread's last completed
	// request, by which its next prompt is expected to be longer. It is cleared
	// when the next request is dispatched, since that prompt includes the
	// output.
	lastResponseTokens int
	// seat is the pod the thread's requests go to, or nil before the thread
	// is seated.
	seat *pod
}

// runningRequest is a request sent to a pod that has not ended yet.
type runningRequest struct {
	thread *thread
	pod    fwkdl.ID
}

// Consumes declares the agent and thread ids as required, so configuration
// loading fails when no agent-identity plugin publishes them.
func (g *GroupScheduler) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			agentidentity.AgentIdentityKey: "",
			agentidentity.ThreadIDKey:      "",
		},
	}
}

// threadOf returns the request's thread, creating it and its session on first
// sight, or nil for a request without an agent id. The caller holds g.mu.
func (g *GroupScheduler) threadOf(request *fwksched.InferenceRequest) *thread {
	agentID, _ := fwksched.ReadRequestAttribute[string](request, agentidentity.AgentIdentityKey)
	if agentID == "" {
		return nil
	}
	threadID, _ := fwksched.ReadRequestAttribute[string](request, agentidentity.ThreadIDKey)
	s := g.sessions[agentID]
	if s == nil {
		s = &session{threads: map[string]*thread{}}
		g.sessions[agentID] = s
	}
	t := s.threads[threadID]
	if t == nil {
		t = &thread{}
		s.threads[threadID] = t
	}
	return t
}

// PreRequest records a request of a session as running on the pod it is sent
// to. Requests without an agent id are not tracked.
func (g *GroupScheduler) PreRequest(_ context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	target := result.PrimaryEndpoint()
	if request == nil || target == nil || target.GetMetadata() == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	t := g.threadOf(request)
	if t == nil {
		return nil
	}
	t.lastResponseTokens = 0
	g.running[request.RequestID] = runningRequest{thread: t, pod: target.GetMetadata().ID}
	return nil
}

// ResponseBody ends a running request on its last call, and records the
// response's output token count on its thread. The count is zero when the
// response carries no usage.
func (g *GroupScheduler) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	r, ok := g.running[request.RequestID]
	if !ok {
		return
	}
	delete(g.running, request.RequestID)
	r.thread.lastResponseTokens = response.Usage.CompletionTokens
}
