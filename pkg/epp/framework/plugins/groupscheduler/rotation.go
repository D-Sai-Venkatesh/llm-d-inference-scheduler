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

// A seated session keeps its seats until room is needed: for the first waiting
// session, or on a pod over its seat budget. Only then does one seat that may
// be given up go, chosen by chooseVictim.

// quantumDone reports whether the session has had its quantum, so that it may
// be asked to give its seats to a waiting session.
func (g *GroupScheduler) quantumDone(s *session) bool {
	return s.numCompletedRequestsSinceSeated >= g.cfg.Quantum
}

// isIdle reports whether the thread's seat may be given to another: it has
// nothing waiting or running, and no activity for the idle time.
func (g *GroupScheduler) isIdle(t *thread, now time.Time) bool {
	return t.numWaitingRequests == 0 && t.numRunningRequests == 0 &&
		now.Sub(t.lastActivityAt).Seconds() >= g.cfg.IdleSeconds
}

// victim is a seat that may be given up: an idle thread's, or all the seats of
// a session whose quantum is done.
type victim struct {
	thread  *thread
	session *session
}

// chooseVictim returns the seat to give up on pod p: the idle thread seated
// there that has been idle the longest; else, of the sessions other than
// protected whose quantum is done and that have a thread seated there, the one
// seated the longest. It reports false when no seat on p may be given up.
func (g *GroupScheduler) chooseVictim(p *pod, protected *session, now time.Time) (victim, bool) {
	var idle *thread
	var done *session
	for t := range p.seatedThreads {
		if g.isIdle(t, now) && (idle == nil || t.lastActivityAt.Before(idle.lastActivityAt)) {
			idle = t
		}
		if s := t.session; s != protected && g.quantumDone(s) && (done == nil || s.seatingNumber < done.seatingNumber) {
			done = s
		}
	}
	switch {
	case idle != nil:
		return victim{thread: idle}, true
	case done != nil:
		return victim{session: done}, true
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
	g.metrics.seatsGivenUp.WithLabelValues(victimQuantumDone, trigger).Inc()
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
		if v, ok := g.chooseVictim(p, nil, now); ok {
			g.giveUp(v, now, triggerOverBudget)
			return true
		}
	}
	return false
}

// giveUpSeatFor gives up one seat for a thread with these blocks that fits
// nowhere, on the best pod for it that has a seat to give up other than
// protected's, and reports whether it did. Room is needed for trigger.
func (g *GroupScheduler) giveUpSeatFor(blocks promptBlocks, protected *session, trigger string, now time.Time) bool {
	hasVictim := func(c podChoice) bool {
		_, ok := g.chooseVictim(c.pod, protected, now)
		return ok
	}
	c := g.choosePod(blocks, hasVictim)
	if c.pod == nil {
		return false
	}
	v, _ := g.chooseVictim(c.pod, protected, now)
	g.giveUp(v, now, trigger)
	return true
}

// startQuantum records that a waiting session got its first seat.
func (g *GroupScheduler) startQuantum(s *session) {
	g.numSeatings++
	s.seatingNumber = g.numSeatings
	s.numCompletedRequestsSinceSeated = 0
}
