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
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// callKind is what a call of a user turn does. With disaggregated prefill and
// decode, a coordinator makes up to three calls for one turn, each tagged with
// the scheduling profile it runs: a probe, and when the P/D decider refuses
// it, a prefill and a decode.
type callKind int

const (
	// decodeCall serves the turn on a decode pod: the turn's only call without
	// disaggregation, or the decode that follows the turn's prefill.
	decodeCall callKind = iota
	// probeCall is a decode call the P/D decider may refuse with a 412 when the
	// decode pod caches too little of the prompt.
	probeCall
	// prefillCall computes the prompt's KV on a prefill pod, from which the
	// decode pod pulls it.
	prefillCall
	// encodeCall runs the vision encoder on one media item.
	encodeCall
)

// callKindOf returns the kind of a call from its headers. A call without a
// profile header is a decode call.
func callKindOf(headers map[string]string) callKind {
	switch headers[reqcommon.EPPProfileHeaderKey] {
	case routing.StagePrefill:
		return prefillCall
	case routing.StageEncode:
		return encodeCall
	}
	if routing.IsConditionalDecode(headers) {
		return probeCall
	}
	return decodeCall
}

// heldTurn is a turn whose probe the P/D decider refused. The turn holds the
// probe's GPU space on its decode pod until its decode call takes it over, so
// that the decode goes at once and pulls the prefilled KV within the lease the
// prefill pod keeps it for.
type heldTurn struct {
	// space is the refused probe, whose GPU space still counts on its pod.
	space *runningRequest
	// numCallsInFlight counts the turn's later calls that arrived and have not
	// ended.
	numCallsInFlight int
	lastActivityAt   time.Time
}

// holdSpace keeps the GPU space of r, a probe the P/D decider refused, for the
// rest of its turn. The caller holds g.mu.
func (g *GroupScheduler) holdSpace(r *runningRequest) {
	g.releaseHold(r.turnKey)
	g.heldTurns[r.turnKey] = &heldTurn{space: r, lastActivityAt: g.now()}
}

// releaseHold gives back the GPU space the turn holds, if any. The caller holds
// g.mu.
func (g *GroupScheduler) releaseHold(turnKey string) {
	if h := g.heldTurns[turnKey]; h != nil {
		h.space.runOn(nil)
		delete(g.heldTurns, turnKey)
	}
}

// releaseExpiredHolds gives back the GPU space of each turn that has had no
// call in flight for the idle time: its decode will not come, or will come too
// late to find the prefilled KV. The caller holds g.mu.
func (g *GroupScheduler) releaseExpiredHolds(now time.Time) {
	for turnKey, h := range g.heldTurns {
		if h.numCallsInFlight == 0 && now.Sub(h.lastActivityAt).Seconds() >= g.cfg.IdleSeconds {
			g.releaseHold(turnKey)
			g.metrics.expiredHolds.Inc()
		}
	}
}

// Less orders the requests in one session's flow-control queue: a call of a
// turn that holds GPU space goes first, since its prefilled KV waits under a
// lease; then the requests of threads that had a seat when they arrived, so
// that a new thread waiting for a seat does not hold its session's other
// threads back; otherwise the request that arrived first goes first. The order
// of two requests is fixed when they arrive, as the queue requires.
func (g *GroupScheduler) Less(a, b flowcontrol.QueueItemAccessor) bool {
	switch {
	case a == nil:
		return false
	case b == nil:
		return true
	}
	callA, callB := queuedCallOf(a), queuedCallOf(b)
	if callA.ofHeldTurn != callB.ofHeldTurn {
		return callA.ofHeldTurn
	}
	if callA.seatedOnArrival != callB.seatedOnArrival {
		return callA.seatedOnArrival
	}
	return a.EnqueueTime().Before(b.EnqueueTime())
}

// queuedCallOf returns what RequestHeader learned about the queued request,
// or nothing for a request the group does not track.
func queuedCallOf(item flowcontrol.QueueItemAccessor) trackedCall {
	original := item.OriginalRequest()
	if original == nil || original.InferenceRequest() == nil {
		return trackedCall{}
	}
	call, _ := fwksched.ReadRequestAttribute[trackedCall](original.InferenceRequest(), trackedCallKey)
	return call
}
