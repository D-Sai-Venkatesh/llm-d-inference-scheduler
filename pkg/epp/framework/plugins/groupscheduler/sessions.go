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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

// session is one agent conversation: the requests that carry one agent id.
type session struct {
	threads map[string]*thread
}

// isAdmitted reports whether the session holds a seat. It is admitted when its
// first thread is seated, and stays admitted while any of its threads is.
func (s *session) isAdmitted() bool {
	for _, t := range s.threads {
		if t.seat != nil {
			return true
		}
	}
	return false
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
	// blocksOnSeat holds the blocks the thread is counted for in its seat's
	// seated space: those of its last request sent there, one list per prompt.
	// They are released when the next prompt replaces them or the thread
	// leaves its seat, when the old request is gone.
	blocksOnSeat [][]prefixhash.BlockHash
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

// findOrCreateThread returns the request's session and thread, creating them
// on first sight. A request without an agent id is a session of its own, keyed
// by its x-request-id header, which a coordinator sends unchanged on every call
// of a turn. The caller holds g.mu.
func (g *GroupScheduler) findOrCreateThread(request *fwksched.InferenceRequest) (*session, *thread) {
	agentID, _ := fwksched.ReadRequestAttribute[string](request, agentidentity.AgentIdentityKey)
	threadID, _ := fwksched.ReadRequestAttribute[string](request, agentidentity.ThreadIDKey)
	if agentID == "" {
		agentID = request.Headers[reqcommon.RequestIDHeaderKey]
		threadID = agentID
	}
	if agentID == "" {
		return nil, nil
	}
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
	return s, t
}

// PreRequest records a request as running on the pod it is sent to, and adds
// its prompt blocks to that pod's cache: the pod now holds them, whether or not
// it is the thread's seat. A request the group does not track is skipped.
func (g *GroupScheduler) PreRequest(_ context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	target := result.PrimaryEndpoint()
	if request == nil || target == nil || target.GetMetadata() == nil {
		return nil
	}
	blocks, tracked := fwksched.ReadRequestAttribute[promptBlocks](request, promptBlocksKey)
	if !tracked {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	_, t := g.findOrCreateThread(request)
	if t == nil {
		return nil
	}
	id := target.GetMetadata().ID
	if p := g.pods[id]; p != nil {
		g.resizeCacheToCPUTier(p)
		addPromptsToCache(p.cache, blocks.prompts)
	}
	g.runningRequests[request.RequestID] = runningRequest{thread: t, pod: id}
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
	r, ok := g.runningRequests[request.RequestID]
	if !ok {
		return
	}
	delete(g.runningRequests, request.RequestID)
	r.thread.lastResponseTokens = response.Usage.CompletionTokens
}
