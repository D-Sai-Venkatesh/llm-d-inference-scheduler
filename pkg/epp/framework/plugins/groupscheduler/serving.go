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

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// servingOrders hold, for each order in which a pod may serve the requests
// waiting on it, whether head a goes before head b.
var servingOrders = map[string]func(a, b *queueHead) bool{
	// The session served longest ago goes first, its blocks being the closest
	// to the eviction end of the pod's cache. A session not served yet goes
	// before any served one.
	servingOrderLeastRecentlyServed: func(a, b *queueHead) bool {
		if a.session.lastDispatchNumber != b.session.lastDispatchNumber {
			return a.session.lastDispatchNumber < b.session.lastDispatchNumber
		}
		return a.enqueued.Before(b.enqueued)
	},
	servingOrderFCFS: func(a, b *queueHead) bool {
		return a.enqueued.Before(b.enqueued)
	},
}

// nextToServe returns the request of an admitted session that goes next, or
// nil. On each pod only the first request in the serving order may go, and
// only when it fits on the pod's GPU: one that does not fit holds the pod, so
// that a large context is not overtaken by small ones. Across pods, the oldest
// of the requests that may go goes. A thread without a seat waits for one,
// including the threads of a session that gave up its seats in this pass. The
// caller holds g.mu.
func (g *GroupScheduler) nextToServe(admitted []*queueHead) *queueHead {
	goesBefore := servingOrders[g.cfg.ServingOrder]
	firstOnPod := map[*pod]*queueHead{}
	for _, h := range admitted {
		if h.thread.seat == nil {
			continue
		}
		if first := firstOnPod[h.thread.seat]; first == nil || goesBefore(h, first) {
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
// already running there: the pod is below maxNumSeqs, and the request's blocks
// fit in the pod's GPU budget. With nothing running any request fits: one
// request is bounded by the model server's maximum model length, which the
// server sizes to fit its own KV.
func (g *GroupScheduler) fitsOnGPU(p *pod, prompts [][]prefixhash.BlockHash) bool {
	if p.numRunningRequests == 0 {
		return true
	}
	if g.cfg.MaxNumSeqs > 0 && p.numRunningRequests >= g.cfg.MaxNumSeqs {
		return false
	}
	space := &p.runningSpace
	return space.numBlocksUsed()+space.numBlocksNotUsed(prompts) <= g.maxBlocksForRunningRequests(p)
}

// startRunning records a dispatched request as running, counted toward its
// session's and thread's running requests. A probe or decode call counts in
// the GPU space of its thread's seat, and in the seat's CPU tier space in place
// of the thread's last blocks; the decode call of a turn that holds GPU space
// takes that space over instead. A prefill call takes no space: it runs on a
// prefill pod, and its turn holds the space its decode will use. The caller
// holds g.mu.
func (g *GroupScheduler) startRunning(h *queueHead) {
	if g.runningRequests[h.requestID] != nil {
		g.endRunning(h.requestID)
	}
	now := g.now()
	h.session.numRunningRequests++
	if h.thread.numWaitingRequests > 0 {
		h.thread.numWaitingRequests--
	}
	h.thread.numRunningRequests++
	h.thread.lastActivityAt = now
	r := &runningRequest{session: h.session, thread: h.thread, kind: h.kind, turnKey: h.turnKey, prompts: h.blocks.prompts, dispatchedAt: now}
	g.runningRequests[h.requestID] = r
	g.notSentRequests[h.requestID] = struct{}{}
	if h.kind == prefillCall {
		return
	}
	g.numDispatches++
	h.session.lastDispatchNumber = g.numDispatches
	g.chargeSeat(h.thread, h.blocks)
	if held := g.heldTurns[h.turnKey]; held != nil && h.ofHeldTurn {
		delete(g.heldTurns, h.turnKey)
		r.pod, r.prompts = held.space.pod, held.space.prompts
		return
	}
	r.runOn(h.thread.seat)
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
	delete(g.notSentRequests, requestID)
	r.session.numRunningRequests--
	r.thread.numRunningRequests--
	r.thread.lastActivityAt = now
	if h := g.heldTurns[r.turnKey]; h != nil && r.kind == prefillCall {
		h.numCallsInFlight--
		h.lastActivityAt = now
	}
	return r
}

// stopCountingUnsent stops counting each running request that has not reached
// PreRequest for the idle time: flow control dropped it, or dispatched another
// request of its queue in its place, and no hook will end it. The caller holds
// g.mu.
func (g *GroupScheduler) stopCountingUnsent(now time.Time) {
	for id := range g.notSentRequests {
		if r := g.runningRequests[id]; r != nil && now.Sub(r.dispatchedAt).Seconds() >= g.cfg.IdleSeconds {
			g.endRunning(id)
			g.metrics.reapedRequests.Inc()
		}
	}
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
