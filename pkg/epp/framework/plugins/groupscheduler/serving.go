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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// servedLongestAgo reports whether head a goes before head b on their pod: the
// session served longest ago goes first, its blocks being the closest to the
// eviction end of the pod's cache. A session not served yet goes before any
// served one.
func servedLongestAgo(a, b *queueHead) bool {
	if a.session.lastDispatchNumber != b.session.lastDispatchNumber {
		return a.session.lastDispatchNumber < b.session.lastDispatchNumber
	}
	return a.enqueued.Before(b.enqueued)
}

// nextToServe returns the request of an admitted session that goes next, or
// nil. On each pod only the first request, the one of the session served
// longest ago, may go, and only when it fits on the pod's GPU: one that does not fit holds the pod, so
// that a large context is not overtaken by small ones. Across pods, the oldest
// of the requests that may go goes. A thread without a seat waits for one,
// including the threads of a session that gave up its seats in this pass. The
// caller holds g.mu.
func (g *GroupScheduler) nextToServe(admitted []*queueHead) *queueHead {
	firstOnPod := map[*pod]*queueHead{}
	for _, h := range admitted {
		if h.thread.seat == nil {
			continue
		}
		if first := firstOnPod[h.thread.seat]; first == nil || servedLongestAgo(h, first) {
			firstOnPod[h.thread.seat] = h
		}
	}
	var next *queueHead
	for p, h := range firstOnPod {
		if g.fitsOnGPU(p, h.blocks.prompts) && (next == nil || h.enqueued.Before(next.enqueued)) {
			next = h
		}
	}
	return next
}

// fitsOnGPU reports whether a request may run on the pod beside the requests
// already running there: its blocks fit in the pod's GPU budget. With nothing
// running any request fits: one request is bounded by the model server's
// maximum model length, which the server sizes to fit its own KV.
func (g *GroupScheduler) fitsOnGPU(p *pod, prompts [][]prefixhash.BlockHash) bool {
	if p.numRunningRequests == 0 {
		return true
	}
	space := &p.runningSpace
	return space.numBlocksUsed()+space.numBlocksNotUsed(prompts) <= g.maxBlocksForRunningRequests(p)
}

// startRunning records the dispatched request w as running, counted toward its
// session's and thread's running requests. A probe or decode call counts in
// the GPU space of its thread's seat, and in the seat's CPU tier space in place
// of the thread's last blocks; the decode call of a turn that holds GPU space
// takes that space over instead. A prefill call takes no space: it runs on a
// prefill pod, and its turn holds the space its decode will use. The caller
// holds g.mu.
func (g *GroupScheduler) startRunning(requestID string, w *waitingRequest) {
	now := g.now()
	s, t, call := w.session, w.thread, w.call
	s.numRunningRequests++
	t.numRunningRequests++
	t.lastActivityAt = now
	r := &runningRequest{session: s, thread: t, kind: call.kind, turnKey: call.turnKey, prompts: call.blocks.prompts, dispatchedAt: now}
	g.runningRequests[requestID] = r
	if call.kind == prefillCall {
		return
	}
	g.numDispatches++
	s.lastDispatchNumber = g.numDispatches
	g.chargeSeat(t, call.blocks)
	if held := g.heldTurns[call.turnKey]; held != nil && call.ofHeldTurn {
		delete(g.heldTurns, call.turnKey)
		r.pod, r.prompts = held.space.pod, held.space.prompts
		return
	}
	r.runOn(t.seat)
}

// endRunning releases a running request's GPU space and counts, and returns
// it, or nil when the request is not running. The caller holds g.mu.
func (g *GroupScheduler) endRunning(requestID string) *runningRequest {
	r := g.stopRunning(requestID)
	if r != nil {
		r.runOn(nil)
	}
	return r
}

// stopRunning removes a running request and its counts, leaving its GPU space
// where it is, and returns it, or nil when the request is not running. A
// prefill call that ends leaves its turn with one call fewer in flight. The
// caller holds g.mu.
func (g *GroupScheduler) stopRunning(requestID string) *runningRequest {
	r := g.runningRequests[requestID]
	if r == nil {
		return nil
	}
	now := g.now()
	delete(g.runningRequests, requestID)
	r.session.numRunningRequests--
	r.thread.numRunningRequests--
	r.thread.lastActivityAt = now
	if h := g.heldTurns[r.turnKey]; h != nil && r.kind == prefillCall {
		h.numCallsInFlight--
		h.lastActivityAt = now
	}
	return r
}

// runOn moves the request's GPU space and count to pod p, or releases them
// when p is nil.
func (r *runningRequest) runOn(p *pod) {
	if r.pod == p {
		return
	}
	if r.pod != nil {
		r.pod.runningSpace.releasePrompts(r.prompts)
		r.pod.numRunningRequests--
	}
	if p != nil {
		p.runningSpace.replacePrompts(nil, r.prompts)
		p.numRunningRequests++
	}
	r.pod = p
}
