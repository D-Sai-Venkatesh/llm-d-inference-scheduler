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
// the cleanup when due. Then a pod over its seat budget gives up one seat. A
// call of a turn that holds GPU space then goes, without checks: its turn
// already took its place, and its prefilled KV waits under a lease. Otherwise
// seats are given, each where it fits best, in this order: to the oldest new
// thread of an admitted session within its quantum, since seated sessions come
// before waiting ones; to the waiting session that joined the admission queue
// first; and, when no session waits, to the oldest new thread of an admitted
// session whose quantum is done. One that fits nowhere has a seat given up for
// it if any may be, never one of its own session's, and is tried again; when
// it still fits nowhere it keeps waiting, and the ones after it are not tried.
// At most one seat is given up per pass. Then the next request of the admitted
// sessions is chosen by nextToServe. A request the group does not track goes
// before it when older. Pick only chooses: a request counts as running once
// flow control dispatches it, in ReserveDispatch.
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
			admitted = append(admitted, head)
		default:
			numWaitingSessions++
			if waiting == nil || head.joinedAdmissionQueueAt().Before(waiting.joinedAdmissionQueueAt()) {
				waiting = head
			}
		}
		return true
	})
	g.metrics.waitingSessions.Set(float64(numWaitingSessions))
	if ofHeldTurn != nil {
		return ofHeldTurn.queue, nil
	}
	newThread, newThreadOfDoneSession := g.oldestNewThreads(admitted)
	if newThread != nil {
		seated, gaveUp := g.seatWhereItFits(newThread, !gaveUpSeat, triggerNewThread, now)
		gaveUpSeat = gaveUpSeat || gaveUp
		if !seated {
			waiting = nil
		}
	}
	if waiting != nil {
		seated, gaveUp := g.seatWhereItFits(waiting, !gaveUpSeat, triggerWaiting, now)
		gaveUpSeat = gaveUpSeat || gaveUp
		if seated {
			numWaitingSessions--
			g.metrics.admissions.Inc()
			g.startQuantum(waiting.session)
			admitted = append(admitted, waiting)
		}
	}
	if newThreadOfDoneSession != nil && numWaitingSessions == 0 && newThreadOfDoneSession.session.isAdmitted() {
		g.seatWhereItFits(newThreadOfDoneSession, !gaveUpSeat, triggerNewThread, now)
	}
	g.metrics.waitingSessions.Set(float64(numWaitingSessions))
	next := g.nextToServe(admitted)
	if untracked != nil && (next == nil || untracked.enqueued.Before(next.enqueued)) {
		return untracked.queue, nil
	}
	if next == nil {
		return nil, nil //nolint:nilnil
	}
	return next.queue, nil
}

// oldestNewThreads returns, among the heads of admitted sessions whose thread
// has no seat, the oldest of a session within its quantum and the oldest of a
// session whose quantum is done, or nil.
func (g *GroupScheduler) oldestNewThreads(admitted []*queueHead) (withinQuantum, quantumDone *queueHead) {
	for _, h := range admitted {
		if h.thread.seat != nil {
			continue
		}
		oldest := &withinQuantum
		if g.quantumDone(h.session) {
			oldest = &quantumDone
		}
		if *oldest == nil || h.enqueued.Before((*oldest).enqueued) {
			*oldest = h
		}
	}
	return withinQuantum, quantumDone
}

// seatWhereItFits seats h's thread on the best pod where it fits, and charges
// its blocks there at once: its request may still wait for the GPU, and the
// next thread to be seated must see the space taken. When it fits nowhere and
// mayGiveUp, one seat is given up for it, never one of its own session's, and
// it is tried again. It reports whether the thread is seated, and whether a
// seat was given up. The caller holds g.mu.
func (g *GroupScheduler) seatWhereItFits(h *queueHead, mayGiveUp bool, trigger string, now time.Time) (seated, gaveUp bool) {
	seated = g.seatOnBestPod(h.thread, h.blocks)
	if !seated && mayGiveUp {
		gaveUp = g.giveUpSeatFor(h.blocks, h.session, trigger, now)
		seated = gaveUp && g.seatOnBestPod(h.thread, h.blocks)
	}
	if seated {
		g.chargeSeat(h.thread, h.blocks)
	}
	return seated, gaveUp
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

// queueHeadOf returns the queue's head request, tracked when the group tracks
// it, or nil when the queue is empty or its head is gone: flow control removes
// a cancelled request from its queue only at its next sweep. The caller holds
// g.mu.
func (g *GroupScheduler) queueHeadOf(queue flowcontrol.FlowQueueAccessor) *queueHead {
	if queue == nil {
		return nil
	}
	item := queue.Peek()
	if item == nil || item.OriginalRequest() == nil {
		return nil
	}
	request := item.OriginalRequest().InferenceRequest()
	if request == nil {
		return nil
	}
	head := &queueHead{queue: queue, requestID: request.RequestID, enqueued: item.EnqueueTime()}
	if _, tracked := fwksched.ReadRequestAttribute[trackedCall](request, trackedCallKey); !tracked {
		return head
	}
	w := g.waitingRequests[request.RequestID]
	if w == nil {
		return nil
	}
	head.tracked, head.trackedCall, head.session, head.thread = true, w.call, w.session, w.thread
	return head
}

// Saturation reports the pool as never saturated. The group holds requests
// back in Pick; a saturation of 1 or more would stop flow control from
// dispatching any request, those of admitted sessions included.
func (g *GroupScheduler) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	return 0
}

// ReserveDispatch starts running the waiting request with this id: flow
// control calls it as the request leaves its queue, with the id of the request
// that really left, which is the head Pick chose unless flow control swept that
// head away in between. It reports whether the request was waiting; one that is
// gone, or that the group does not track, changes nothing.
func (g *GroupScheduler) ReserveDispatch(requestID string) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	w := g.removeWaiting(requestID)
	if w == nil {
		return false
	}
	g.startRunning(requestID, w)
	return true
}

// ReleaseDispatch does nothing: a dispatched request keeps counting until it
// ends or is abandoned, both of which the plugin sees.
func (g *GroupScheduler) ReleaseDispatch(string) bool {
	return false
}
