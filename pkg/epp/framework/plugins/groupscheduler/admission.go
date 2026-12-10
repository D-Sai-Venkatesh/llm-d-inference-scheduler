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
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// queueHead is the head request of one flow-control queue, which holds the
// requests of one session in arrival order.
type queueHead struct {
	queue     flowcontrol.FlowQueueAccessor
	requestID string
	enqueued  time.Time
	// tracked is false for a request the group neither admits nor counts.
	tracked bool
	trackedCall
	session *session
	thread  *thread
}

// NewState returns no per-band state: the group keeps its state in the plugin.
func (g *GroupScheduler) NewState(context.Context) any { return nil }

// Pick chooses the queue whose head request is dispatched next. It first runs
// the cleanup when due. Then a pod over its seat budget gives up one seat. Then the waiting session that joined
// the admission queue first is seated where it fits best; when it fits
// nowhere, one seat is given up for it if any may be, and it is tried again;
// when it still fits nowhere it keeps waiting, and no session behind it is
// tried. At most one seat is given up per pass. Then the next request of the
// admitted sessions under their in-flight cap is chosen by nextToServe. A
// request the group does not track goes before it when older. A call of a turn
// that holds GPU space goes before all of them, without checks: its turn
// already took its place, and its prefilled KV waits under a lease.
func (g *GroupScheduler) Pick(ctx context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
	if band == nil {
		return nil, nil //nolint:nilnil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	now := g.now()
	g.cleanUpIfDue(ctx, now)
	g.releaseExpiredHolds(now)
	gaveUpSeat := g.giveUpSeatOnOverBudgetPod(now)
	var ofHeldTurn, untracked, waiting *queueHead
	var admitted []*queueHead
	numWaitingSessions := 0
	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		head := g.queueHeadOf(queue)
		switch {
		case head == nil:
		case !head.tracked:
			if untracked == nil || head.enqueued.Before(untracked.enqueued) {
				untracked = head
			}
		case head.ofHeldTurn:
			if ofHeldTurn == nil || head.enqueued.Before(ofHeldTurn.enqueued) {
				ofHeldTurn = head
			}
		case head.session.isAdmitted():
			if head.session.numRunningRequests < g.cfg.MaxInFlightRequestsPerSession {
				admitted = append(admitted, head)
			}
		default:
			numWaitingSessions++
			if waiting == nil || head.joinedAdmissionQueueAt().Before(waiting.joinedAdmissionQueueAt()) {
				waiting = head
			}
		}
		return true
	})
	if ofHeldTurn != nil {
		g.startRunning(ofHeldTurn)
		return ofHeldTurn.queue, nil
	}
	if waiting != nil {
		seated := g.seatOnBestPod(waiting.thread, waiting.blocks, false)
		if !seated && !gaveUpSeat && g.giveUpSeatForWaiter(waiting.blocks, now) {
			seated = g.seatOnBestPod(waiting.thread, waiting.blocks, false)
		}
		if seated {
			numWaitingSessions--
			g.metrics.admissions.Inc()
			g.startQuantum(waiting.session)
			// Charged when seated: its request may still wait for the GPU, and
			// the next waiting session must see the space taken.
			g.chargeSeat(waiting.thread, waiting.blocks)
			if waiting.session.numRunningRequests < g.cfg.MaxInFlightRequestsPerSession {
				admitted = append(admitted, waiting)
			}
		}
	}
	g.metrics.waitingSessions.Set(float64(numWaitingSessions))
	next := g.nextToServe(admitted)
	if untracked != nil && (next == nil || untracked.enqueued.Before(next.enqueued)) {
		return untracked.queue, nil
	}
	if next == nil {
		return nil, nil //nolint:nilnil
	}
	g.startRunning(next)
	return next.queue, nil
}

// joinedAdmissionQueueAt is when the head's session joined the admission
// queue: when its oldest waiting request arrived, or, when later, when it lost
// its last seat.
func (h *queueHead) joinedAdmissionQueueAt() time.Time {
	if h.session.lostLastSeatAt.After(h.enqueued) {
		return h.session.lostLastSeatAt
	}
	return h.enqueued
}

// queueHeadOf returns the queue's head request, or nil when the queue is
// empty. The caller holds g.mu.
func (g *GroupScheduler) queueHeadOf(queue flowcontrol.FlowQueueAccessor) *queueHead {
	if queue == nil {
		return nil
	}
	item := queue.Peek()
	if item == nil {
		return nil
	}
	request := item.OriginalRequest().InferenceRequest()
	if request == nil {
		return nil
	}
	head := &queueHead{queue: queue, requestID: request.RequestID, enqueued: item.EnqueueTime()}
	call, ok := fwksched.ReadRequestAttribute[trackedCall](request, trackedCallKey)
	if !ok {
		return head
	}
	s, t := g.findOrCreateThread(request)
	if t == nil {
		return head
	}
	head.tracked, head.trackedCall, head.session, head.thread = true, call, s, t
	return head
}

// Saturation reports the pool as never saturated. The group holds requests
// back in Pick; a saturation of 1 or more would stop flow control from
// dispatching any request, those of admitted sessions included.
func (g *GroupScheduler) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	return 0
}
