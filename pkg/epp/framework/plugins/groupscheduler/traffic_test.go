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
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// queuedRequest is the head of one flow-control queue: a request of
// agent/thread that arrived at second arrived. Without tokens it is not
// tracked, unless its turn holds GPU space. It is a call of kind call of the
// turn whose key is turn, or a turn of its own when turn is empty.
type queuedRequest struct {
	id      string
	agent   string
	thread  string
	tokens  []uint32
	arrived int
	turn    string
	call    callKind
}

// testTraffic drives the scheduler as the EPP does: a request goes through
// RequestHeader once, when it arrives, and the later hooks get that same
// request. It owns the scheduler's clock, which starts at start.
type testTraffic struct {
	t        *testing.T
	g        *GroupScheduler
	start    time.Time
	clock    time.Time
	requests map[string]*fwksched.InferenceRequest
}

func newTestTraffic(t *testing.T, g *GroupScheduler) *testTraffic {
	start := time.Unix(1_000_000, 0)
	tr := &testTraffic{t: t, g: g, start: start, clock: start, requests: map[string]*fwksched.InferenceRequest{}}
	g.now = func() time.Time { return tr.clock }
	return tr
}

// at sets the clock to second s.
func (tr *testTraffic) at(s int) {
	tr.clock = tr.start.Add(time.Duration(s) * time.Second)
}

// arrive returns the request, sending it through RequestHeader at its arrival
// the first time.
func (tr *testTraffic) arrive(h queuedRequest) *fwksched.InferenceRequest {
	if r := tr.requests[h.id]; r != nil {
		return r
	}
	clock := tr.clock
	tr.at(h.arrived)
	r := newTestCall(tr.t, tr.g, h)
	tr.clock = clock
	tr.requests[h.id] = r
	return r
}

// pick runs Pick over a band whose queue heads are the given requests, and
// returns the id of the request whose queue Pick chose, or "" when it chose
// none. As flow control does, it then dispatches the chosen queue's head,
// reserving it.
func (tr *testTraffic) pick(heads ...queuedRequest) string {
	tr.t.Helper()
	queues := make([]flowcontrol.FlowQueueAccessor, 0, len(heads))
	for _, h := range heads {
		queues = append(queues, &mocks.MockFlowQueueAccessor{
			LenV: 1,
			PeekV: &mocks.MockQueueItemAccessor{
				EnqueueTimeV:     tr.start.Add(time.Duration(h.arrived) * time.Second),
				OriginalRequestV: &mocks.MockFlowControlRequest{InferenceRequestV: tr.arrive(h)},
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
	picked, err := tr.g.Pick(tr.t.Context(), band)
	require.NoError(tr.t, err)
	for i, q := range queues {
		if q == picked {
			tr.g.ReserveDispatch(tr.arrive(heads[i]).RequestID)
			return heads[i].id
		}
	}
	return ""
}

// known returns the request with this id, or one the scheduler has never seen.
func (tr *testTraffic) known(id string) *fwksched.InferenceRequest {
	if r := tr.requests[id]; r != nil {
		return r
	}
	return &fwksched.InferenceRequest{RequestID: id}
}

// sendTo runs PreRequest for the request, sent to the named pod.
func (tr *testTraffic) sendTo(id, pod string) {
	require.NoError(tr.t, tr.g.PreRequest(tr.t.Context(), tr.known(id), sentToPod(pod)))
}

// respond runs ResponseBody for the request; with endOfStream its response
// ends, carrying outputTokens completion tokens.
func (tr *testTraffic) respond(id string, endOfStream bool, outputTokens int) {
	response := &fwkrh.Response{EndOfStream: endOfStream}
	response.Usage.CompletionTokens = outputTokens
	tr.g.ResponseBody(tr.t.Context(), tr.known(id), response, nil)
}

// abandon runs RequestAbandoned for the request.
func (tr *testTraffic) abandon(id string) {
	tr.g.RequestAbandoned(tr.t.Context(), tr.known(id))
}

// trafficStep happens at second at. It runs Pick over heads and expects the
// queue of want, or none when want is empty. Instead, ended ends that
// request's response with outputTokens, abandoned abandons it, arrives lets a
// request arrive without reaching the head of its queue, reserved has flow
// control dispatch that request without Pick choosing it, sent sends that
// request to the pod sentTo, and removePod removes that pod.
type trafficStep struct {
	at           int
	heads        []queuedRequest
	want         string
	ended        string
	outputTokens int
	abandoned    string
	arrives      *queuedRequest
	reserved     string
	sent         string
	sentTo       string
	removePod    string
}

// run plays the steps; eps holds the pods by name, for removePod.
func (tr *testTraffic) run(steps []trafficStep, eps map[string]*fwkdl.ModelServer) {
	tr.t.Helper()
	for i, s := range steps {
		tr.at(s.at)
		switch {
		case s.ended != "":
			tr.respond(s.ended, true, s.outputTokens)
		case s.abandoned != "":
			tr.abandon(s.abandoned)
		case s.arrives != nil:
			tr.arrive(*s.arrives)
		case s.reserved != "":
			tr.g.ReserveDispatch(tr.known(s.reserved).RequestID)
		case s.sent != "":
			tr.sendTo(s.sent, s.sentTo)
		case s.removePod != "":
			require.NoError(tr.t, tr.g.Extract(tr.t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: eps[s.removePod]}))
		default:
			require.Equal(tr.t, s.want, tr.pick(s.heads...), "step %d", i)
		}
	}
}
