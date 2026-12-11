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
)

// A seated session keeps its seats until room is needed: for a thread that
// fits on no pod, or on a pod over its seat budget. Only then does one seat go,
// chosen by chooseVictim.

// quantumDone reports whether the session has had its quantum, so that it may
// be asked to give its seats to a waiting session.
func (g *GroupScheduler) quantumDone(s *session) bool {
	return s.numCompletedRequestsSinceSeated >= g.cfg.Quantum
}

// isIdle reports whether the thread's seat may be given up for a thread of
// asker: it has nothing running and no activity for the idle time, and nothing
// waiting unless it is one of asker's own threads, whose waiting requests wait
// behind asker's thread and cannot run before it.
func (g *GroupScheduler) isIdle(t *thread, asker *session, now time.Time) bool {
	return t.numRunningRequests == 0 && (t.numWaitingRequests == 0 || t.session == asker) &&
		now.Sub(t.lastActivityAt).Seconds() >= g.cfg.IdleSeconds
}

// victim is a seat that may be given up: an idle thread's, or all the seats of
// a session.
type victim struct {
	thread  *thread
	session *session
}

// chooseVictim returns the seat to give up on pod p: the idle thread seated
// there that has been idle the longest; else, of the sessions other than asker
// with a thread seated there, the one with the most requests completed since it
// was seated, or of those the one seated the longest. To seat a thread of
// asker, that session must have completed its quantum. On a pod over its seat
// budget, which has no asker, it need not, but the pod's only session keeps
// its seats: the pod took it when empty, and would take it back. It reports
// false when no seat on p may be given up.
func (g *GroupScheduler) chooseVictim(p *pod, asker *session, overBudget bool, now time.Time) (victim, bool) {
	var idle *thread
	var leaver *session
	sessions := map[*session]struct{}{}
	for t := range p.seatedThreads {
		s := t.session
		sessions[s] = struct{}{}
		if g.isIdle(t, asker, now) && (idle == nil || t.lastActivityAt.Before(idle.lastActivityAt)) {
			idle = t
		}
		if s == asker || (!overBudget && !g.quantumDone(s)) {
			continue
		}
		if leaver == nil || s.numCompletedRequestsSinceSeated > leaver.numCompletedRequestsSinceSeated ||
			(s.numCompletedRequestsSinceSeated == leaver.numCompletedRequestsSinceSeated && s.seatingNumber < leaver.seatingNumber) {
			leaver = s
		}
	}
	switch {
	case idle != nil:
		return victim{thread: idle}, true
	case leaver != nil && (!overBudget || len(sessions) > 1):
		return victim{session: leaver}, true
	}
	return victim{}, false
}

// giveUp releases the victim's seats, room being needed for trigger. A session
// that leaves its seats this way, rotated out, leaves as a whole.
func (g *GroupScheduler) giveUp(v victim, now time.Time, trigger string) {
	if v.thread != nil {
		g.metrics.seatsGivenUp.WithLabelValues(victimIdleThread, trigger).Inc()
		g.releaseSeat(v.thread, now)
		return
	}
	label := victimMidQuantum
	if g.quantumDone(v.session) {
		label = victimQuantumDone
	}
	g.metrics.seatsGivenUp.WithLabelValues(label, trigger).Inc()
	for _, t := range v.session.threads {
		if t.seat != nil {
			g.releaseSeat(t, now)
		}
	}
}

// releaseSeat takes the thread's seat away: its blocks leave the pod's seated
// space and stay in the pod's cache. A session that loses its last seat joins
// the admission queue at this moment, behind the sessions waiting already.
func (g *GroupScheduler) releaseSeat(t *thread, now time.Time) {
	p := t.seat
	p.seatedSpace.releasePrompts(t.blocksOnSeat)
	delete(p.seatedThreads, t)
	t.seat, t.blocksOnSeat = nil, nil
	if !t.session.isAdmitted() {
		t.session.lostLastSeatAt = now
	}
}

// isOverBudget reports whether the pod's seated threads, with their growth,
// take more than its seat budget.
func (g *GroupScheduler) isOverBudget(p *pod) bool {
	return p.seatedSpace.numBlocksUsed()+g.numGrowthBlocks(p) > g.maxBlocksForSeatedThreads(p)
}

// giveUpSeatOnOverBudgetPod gives up one seat on a pod over its seat budget,
// and reports whether it did.
func (g *GroupScheduler) giveUpSeatOnOverBudgetPod(now time.Time) bool {
	for _, p := range g.pods {
		if !g.isOverBudget(p) {
			continue
		}
		if v, ok := g.chooseVictim(p, nil, true, now); ok {
			g.giveUp(v, now, triggerOverBudget)
			return true
		}
	}
	return false
}

// startQuantum records that a waiting session got its first seat.
func (g *GroupScheduler) startQuantum(s *session) {
	g.numSeatings++
	s.seatingNumber = g.numSeatings
	s.numCompletedRequestsSinceSeated = 0
}
