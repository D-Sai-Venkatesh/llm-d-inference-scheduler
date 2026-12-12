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
	"slices"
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
// the threads without a seat are seated by seatSeekers, and the next request
// of the admitted sessions is chosen by nextToServe. A request the group does
// not track goes before it when older. Pick only chooses: a request counts as
// running once flow control dispatches it, in ReserveDispatch.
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
	var ofHeldTurn, untracked *queueHead
	var admitted, waiting []*queueHead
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
			waiting = append(waiting, head)
		}
		return true
	})
	g.metrics.waitingSessions.Set(float64(len(waiting)))
	if ofHeldTurn != nil {
		return ofHeldTurn.queue, nil
	}
	admittedNow := g.seatSeekers(admitted, waiting, !gaveUpSeat, now)
	g.metrics.waitingSessions.Set(float64(len(waiting) - len(admittedNow)))
	next := g.nextToServe(append(admitted, admittedNow...), len(waiting) > len(admittedNow))
	if untracked != nil && (next == nil || untracked.enqueued.Before(next.enqueued)) {
		return untracked.queue, nil
	}
	if next == nil {
		return nil, nil //nolint:nilnil
	}
	return next.queue, nil
}

// seatSeekers seats the threads without a seat, and returns the heads of the
// waiting sessions it seated, which are admitted now. They are taken in this
// order: the new threads of admitted sessions within their quantum, oldest
// first, since seated sessions come before waiting ones; the waiting sessions,
// by beforeInAdmission; and the new threads of admitted sessions whose quantum
// is done, oldest first, so that a session that keeps spawning threads cannot
// keep others out. Each is seated on the best pod
// where it fits that no thread ahead of it has claimed, and its blocks are
// charged there at once: its request may still wait for the GPU, and the next
// one to be seated must see the space taken. One that fits on none keeps the pod
// it claimed, unless one ahead of it claimed that pod in this pass, or claims the
// unclaimed pod it is the least short of room on; when every pod is claimed it
// waits. Seats are given up for it only there, so that one large thread does not
// scatter victims over the pods, and no thread behind it is seated there
// meanwhile, so that smaller ones do not take the room freed for it. When mayGiveUp, one seat on its claimed pod is given up for the first
// that has one to give, by chooseVictim, never one of its own session's but its
// idle threads, and it is tried again. A new thread whose session gave up its
// seats in this pass is not seated: its session waits in the admission queue.
// The caller holds g.mu.
func (g *GroupScheduler) seatSeekers(admitted, waiting []*queueHead, mayGiveUp bool, now time.Time) []*queueHead {
	var withinQuantum, quantumDone []*queueHead
	for _, h := range admitted {
		switch {
		case h.thread.seat != nil:
		case g.quantumDone(h.session):
			quantumDone = append(quantumDone, h)
		default:
			withinQuantum = append(withinQuantum, h)
		}
	}
	oldestFirst := func(a, b *queueHead) int { return a.enqueued.Compare(b.enqueued) }
	slices.SortFunc(withinQuantum, oldestFirst)
	slices.SortFunc(quantumDone, oldestFirst)
	slices.SortFunc(waiting, beforeInAdmission)
	seekers := slices.Concat(withinQuantum, waiting, quantumDone)
	seeking := map[*thread]bool{}
	for _, h := range seekers {
		seeking[h.thread] = true
	}
	for t := range g.claims {
		if !seeking[t] {
			delete(g.claims, t)
		}
	}
	claimedBy := map[*pod]*thread{}
	isWaiting := map[*queueHead]bool{}
	for _, h := range waiting {
		isWaiting[h] = true
	}
	var admittedNow []*queueHead
	for _, h := range seekers {
		s, t := h.session, h.thread
		if t.seat != nil || (!isWaiting[h] && !s.isAdmitted()) {
			continue
		}
		if p := g.claims[t]; p != nil {
			if claimedBy[p] == nil {
				claimedBy[p] = t
			} else {
				delete(g.claims, t)
			}
		}
		wasAdmitted := s.isAdmitted()
		open := func(p *pod) bool { return claimedBy[p] == nil || claimedBy[p] == t }
		seated := g.seatOnBestPod(t, h.blocks, open)
		if !seated {
			p := g.claims[t]
			if p == nil {
				if p = g.claimPod(h.blocks, claimedBy); p == nil {
					continue
				}
				g.claims[t], claimedBy[p] = p, t
				g.metrics.claims.Inc()
			}
			if !mayGiveUp {
				continue
			}
			v, ok := g.chooseVictim(p, s, false, now)
			if !ok {
				continue
			}
			trigger := triggerNewThread
			if !wasAdmitted {
				trigger = triggerWaiting
			}
			g.giveUp(v, now, trigger)
			mayGiveUp = false
			if seated = g.seatOnBestPod(t, h.blocks, open); !seated {
				continue
			}
		}
		g.chargeSeat(t, h.blocks)
		if p := g.claims[t]; p != nil {
			delete(claimedBy, p)
			delete(g.claims, t)
		}
		if !wasAdmitted {
			g.metrics.admissions.Inc()
			g.startQuantum(s)
			admittedNow = append(admittedNow, h)
		}
	}
	return admittedNow
}

// claimPod returns the pod that a thread with these blocks, fitting on none,
// claims: of the pods not claimed yet, the one it is the least short of room
// on, then the lowest pod id; nil when every pod is claimed. The caller holds
// g.mu.
func (g *GroupScheduler) claimPod(blocks promptBlocks, claimedBy map[*pod]*thread) *pod {
	var best podChoice
	for _, c := range g.podChoices(blocks) {
		if claimedBy[c.pod] != nil {
			continue
		}
		if best.pod == nil || c.freeBlocksAfterSeating > best.freeBlocksAfterSeating ||
			(c.freeBlocksAfterSeating == best.freeBlocksAfterSeating && c.id < best.id) {
			best = c
		}
	}
	return best.pod
}

// beforeInAdmission orders the waiting sessions: those never seated first, so
// that a new session's first turn does not wait for sessions that have had a
// stay, then each by when it joined the admission queue.
func beforeInAdmission(a, b *queueHead) int {
	if aNew, bNew := a.session.seatingNumber == 0, b.session.seatingNumber == 0; aNew != bNew {
		if aNew {
			return -1
		}
		return 1
	}
	return a.joinedAdmissionQueueAt().Compare(b.joinedAdmissionQueueAt())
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
