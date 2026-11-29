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

package groupsched

// THE PASS. One decision per call, six steps in a fixed order — and the order IS the policy: the
// counts are derived before anything reads them, the queue is reconciled before the cold charges
// read it, the budget pressure is applied before anybody is seated, and the seat is taken before
// dispatch scores the seats.

import (
	"fmt"
	"sort"
	"time"
)

// Pass is THE PASS, in six steps, and the order is the policy. It answers ONE question — which head
// runs next — so it returns the index into heads, or -1 when there is nothing to serve. The engine a
// head was served on is a fact the pass LEAVES BEHIND (the winner's released record, resolved to its
// thread's binding), not a second return value: no production caller wants it, and a return value
// only the tests read is a return value that will drift.
//
//	tidy              the derived counts, the reaps, the leavers (before anything reads a count)
//	markRunning       which seats have a turn running, from those counts (the GPU side)
//	syncQueue         reconciles the SHARED waiter queue with this pass's heads
//	deriveColdCharges the cold charges, AFTER syncQueue: they read waitingSince, which it writes
//	enforceBudgets    the per-engine budget pressure, before anybody is seated
//	seatWaiters       the shared queue's head to the engine admission chooses
//	dispatch          the winning thread head on its seat engine, or the fall-through
func (s *Scheduler) Pass(heads []Head, now time.Time) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.now = now
	s.tidy(now)
	s.markRunning()
	s.syncQueue(heads, now)
	s.deriveColdCharges()
	s.enforceBudgets(now)
	s.seatWaiters(now)
	return s.dispatch(heads, now)
}

// tidy is the pass's housekeeping, and the ORDER is the point: derive the cold charges, reap the
// records nothing can settle any more, then drain the threads already leaving — each step leaves the
// state the next one reads.
func (s *Scheduler) tidy(now time.Time) {
	s.derive()
	s.reapRequests(now)
	s.drainExiting(now)
}

// markRunning sets every seat's RUNNING state from its thread's derived counts: a seat runs while a
// turn of it is released or at a pod. It is read from the counts tidy just derived, so a turn that
// ended, was abandoned, or whose window outlived S stops counting here, before any decision reads it.
// Only a CPU-tier group keeps it: without a tier nothing reads it, and the one-level path stays the
// one it was.
func (s *Scheduler) markRunning() {
	if !s.tiered() {
		return
	}
	for _, g := range s.groups {
		for id, m := range g.threads {
			g.index.SetRunning(id, m.busy())
		}
	}
}

// enforceBudgets is MEMORY PRESSURE over every active engine, before this pass seats anybody.
func (s *Scheduler) enforceBudgets(now time.Time) {
	for _, g := range s.activeGroups() {
		s.enforceBudget(g, now)
	}
}

// syncQueue reconciles the SHARED waiter queue with the heads this pass was handed: a seated
// thread's presence and class are refreshed, an unseated thread's head enters the queue, and
// whatever the framework no longer offers leaves it.
func (s *Scheduler) syncQueue(heads []Head, now time.Time) {
	present := map[string]time.Time{}
	for _, h := range heads {
		if h.Thread == "" {
			continue
		}
		if len(h.Chains) == 0 {
			// no tokens, no cost: the request cannot be seated or charged, so it is served like
			// anonymous traffic (pass-through, last) and never enters the shared queue.
			s.noteAnomaly(anomalyNoTokens)
			continue
		}
		present[h.Thread] = h.Arrival
		if g := s.groupOf(h.Thread); g != nil {
			if m, seated := g.threads[h.Thread]; seated {
				if h.FairnessID != "" && m.fairnessID != h.FairnessID {
					m.fairnessID = h.FairnessID
				}
				if h.WireID != "" {
					m.wireID = h.WireID
				}
				if m.waitingSince.IsZero() || h.Arrival.Before(m.waitingSince) {
					m.waitingSince = h.Arrival
				}
				// the head's own cost and class, for the re-queue an exit may have to make
				m.headChains, m.headReturner = h.Chains, h.Returner
				m.lastActivity = now
				continue
			}
		}
		// unseated: its demand is ADMISSION, so it waits in the one shared queue
		w, ok := s.waiters[h.Thread]
		if !ok {
			w = &waiter{id: h.Thread}
			s.waiters[h.Thread] = w
		}
		// the class rides with the HEAD: thread identity knows whether this is the thread's first
		// turn
		w.returner = h.Returner
		w.fairnessID = h.FairnessID
		w.wireID = h.WireID
		w.chains = h.Chains
		w.reqID = h.ReqID
		// the oldest arrival is what the wait is measured from: a fan-out re-arrival does not reset
		// it
		if w.since.IsZero() || h.Arrival.Before(w.since) {
			w.since = h.Arrival
		}
	}
	// vanished: threads clear their waiting marker; waiters leave
	for _, g := range s.activeGroups() {
		for id, m := range g.threads {
			if _, ok := present[id]; !ok {
				m.waitingSince = time.Time{}
			}
		}
	}
	for id := range s.waiters {
		if _, ok := present[id]; !ok {
			delete(s.waiters, id)
		}
	}
}

// dispatch hands the pass's decision back: among the heads whose thread is SEATED and within its
// in-flight cap, one head per engine (oldest arrival first), the engine whose queued demand per seat
// is highest wins, and its turn's chain is charged in this same critical section. With no thread head
// dispatchable, the OLDEST head that has neither a thread nor a costed chain passes through — an
// anonymous request, or a thread head whose render produced no tokens.
func (s *Scheduler) dispatch(heads []Head, now time.Time) int {
	// The same group set enforceBudgets saw: nothing between them (the seat and the exits
	// inside seatWaiters) creates or deletes a group, and s.mu is held throughout.
	groups := s.activeGroups()
	type cand struct {
		i      int
		h      Head
		engine string
	}
	perEngine := make(map[string][]cand, len(groups))
	for i, h := range heads {
		if h.Thread == "" {
			continue // anonymous traffic is not tracked (passes through last)
		}
		g := s.groupOf(h.Thread)
		if g == nil {
			continue // unseated: its head is ADMISSION, handled by seatWaiters
		}
		m, seated := g.threads[h.Thread]
		if !seated || g.index.Exiting(h.Thread) {
			continue
		}
		if m.inflight+m.pending >= s.cfg.InFlightCap {
			continue
		}
		perEngine[g.id] = append(perEngine[g.id], cand{i: i, h: h, engine: g.id})
	}
	type best struct {
		c     cand
		score float64
		// what this engine's choice did, counted only if it is the pass's DISPATCH (the loop runs ~1,000 passes a
		// second while the GPU gate holds; counting per pass would count the same decision a thousand times)
		overtook        string // the in-group order whose choice overtook an older seated turn ("" = none)
		protected       bool
		protectedBlocks int
		declined        bool
		skipped         int
	}
	var winner *best
	for _, g := range groups {
		cands := perEngine[g.id]
		if len(cands) == 0 {
			continue
		}
		// quantumDoneLast: while anyone waits outside, a quantum-complete member's turn goes behind every
		// other member's (oldest-first within each class); with nobody waiting, plain oldest-first
		qdLast := s.cfg.QuantumDoneLast && len(s.waiters) > 0
		sizeWait := s.cfg.SizeWaitOrder
		lrs := s.cfg.LeastRecentlyServed
		sort.SliceStable(cands, func(x, y int) bool {
			if lrs {
				// least recently served first (the stalest chain); a member not yet served this stay (zero) before
				// everyone; ties fall through to arrival order
				lx, ly := g.threads[cands[x].h.Thread].lastServed, g.threads[cands[y].h.Thread].lastServed
				if !lx.Equal(ly) {
					return lx.Before(ly)
				}
			}
			if qdLast {
				dx, dy := s.quantumDone(g, cands[x].h.Thread), s.quantumDone(g, cands[y].h.Thread)
				if dx != dy {
					return !dx
				}
			}
			if sizeWait {
				hx, hy := cands[x].h, cands[y].h
				if hx.Returner != hy.Returner {
					return !hx.Returner // a thread's first turn first: newcomers first, inside the group too
				}
				if hx.Returner {
					px := float64(PromptTokens(hx.Chains)) * nonNegative(now.Sub(hx.Arrival))
					py := float64(PromptTokens(hy.Chains)) * nonNegative(now.Sub(hy.Arrival))
					if px != py {
						return px > py
					}
				}
			}
			return cands[x].h.Arrival.Before(cands[y].h.Arrival)
		})
		// the head of the order (oldest-first, or sizeWaitOrder's) is the first one
		chosen := &cands[0]
		// THE STRICT RULE's step 2 (protect.go): the time order's candidate goes, unless its write would evict a
		// protectable queued member's blocks and serving that member first is a net save. Decided per pass through
		// the engine's memo; COUNTED only if this choice is the pass's dispatch (below).
		protected, protectedBlocks, declined, skipped := false, 0, false, 0
		if lrs && !s.plainLRS && g.tier != nil && len(cands) > 1 {
			rest := make([]Head, len(cands)-1)
			for k := range rest {
				rest[k] = cands[k+1].h
			}
			j, a, dec, sk := s.protectDecision(g, cands[0].h, rest)
			skipped = sk
			if j >= 0 {
				chosen, protected, protectedBlocks = &cands[j+1], true, a
			} else {
				declined = dec
			}
		}
		overtook := ""
		if sizeWait || lrs {
			for k := range cands {
				if &cands[k] != chosen && cands[k].h.Arrival.Before(chosen.h.Arrival) {
					// an older turn is overtaken by the in-group order's choice (proof it fires — counted at dispatch)
					overtook = "size-wait"
					if lrs {
						overtook = "least-recently-served"
					}
					break
				}
			}
		}
		if qdLast && !s.quantumDone(g, chosen.h.Thread) {
			// the order deferred a quantum-complete member's OLDER turn: count it (proof it fires)
			for _, c := range cands[1:] {
				if s.quantumDone(g, c.h.Thread) && !c.h.Arrival.After(chosen.h.Arrival) {
					s.counters.quantumDoneDeferred++
					s.metrics.ObserveQuantumDoneDeferred(engineLabel(g.id))
					break
				}
			}
		}
		// THE GPU SIDE (with a CPU tier the seats outgrow the GPU): the head of the order runs only if it
		// fits the GPU budget beside the seats already running. Strict head-of-line: a held head holds the
		// ones behind it, so a large context is never overtaken by small ones.
		if s.gpuHolds(g, chosen.h) {
			s.metrics.ObserveRunGateHeld(engineLabel(g.id))
			continue
		}
		score := s.queuedPerSeat(g)
		if winner == nil || score > winner.score ||
			(score == winner.score && chosen.h.Arrival.Before(winner.c.h.Arrival)) ||
			(score == winner.score && chosen.h.Arrival.Equal(winner.c.h.Arrival) && g.id < winner.c.engine) {
			winner = &best{c: *chosen, score: score, overtook: overtook, protected: protected,
				protectedBlocks: protectedBlocks, declined: declined, skipped: skipped}
		}
	}
	if winner != nil {
		g := s.groups[winner.c.engine]
		m := g.threads[winner.c.h.Thread]
		// the in-group order's proofs, counted once per DISPATCH
		if winner.overtook != "" {
			s.counters.sizeWaitOvertakes++
			s.metrics.ObserveDispatchOvertake(engineLabel(g.id), winner.overtook)
		}
		if winner.protected {
			s.counters.protected++
			s.counters.protectedBlocks += int64(winner.protectedBlocks)
			s.metrics.ObserveProtect(engineLabel(g.id), "protected", winner.protectedBlocks)
		} else if winner.declined {
			s.counters.protectDeclined++
			s.metrics.ObserveProtect(engineLabel(g.id), "declined", 0)
		}
		if winner.skipped > 0 {
			s.counters.protectSkippedWaiting++
			s.counters.protectSkippedBlocks += int64(winner.skipped)
			s.metrics.ObserveProtectSkippedWaiting(engineLabel(g.id), winner.skipped)
		}
		// the strict rule's streak: protections in a row, closed (and observed) by the next unprotected dispatch
		if winner.protected {
			if g.protectStreak == 0 {
				g.protectSince = now
			}
			g.protectStreak++
		} else if g.protectStreak > 0 {
			s.metrics.ObserveProtectStreak(engineLabel(g.id), g.protectStreak, now.Sub(g.protectSince).Seconds())
			g.protectStreak = 0
		}
		// THE OBSERVABLES ARE READ BEFORE THE CHARGE: the resident prefix as the decision found it.
		// Read after the Grow it would be the whole chain every time — a 100% predicted hit rate
		// that measures nothing.
		obs := s.observablesFor(g, winner.c.h, now)
		// THE DISPATCHED TURN'S CHAIN IS CHARGED HERE, as the pass's winner — in this pass's
		// critical section, so the charge is exact and atomic with the decision.
		if len(winner.c.h.Chains) > 0 {
			g.index.Grow(m.id, winner.c.h.Chains)
		}
		// THE GROUP'S OWN TIER INDEX (ownTierIndex) follows the engine: the dispatched chain is touched
		// as vLLM's lookup touches it, after the prediction is read (before the touch it says what the
		// tier holds; after, everything).
		if g.tier != nil {
			s.observeTierPrediction(g, m, winner.c.h.Chains)
			s.recordTier(g, winner.c.h.Chains, tierCauseDispatch)
		}
		m.lastDispatch = now
		m.lastServed = now
		// The request is RELEASED: it is neither queued nor in flight until PreRequest records it,
		// and the record written here is what every later hook resolves it by.
		s.release(m, winner.c.h.ReqID, winner.c.h.Chains, now, obs)
		if s.tiered() {
			g.index.SetRunning(m.id, true)
		}
		m.lastActivity = now
		g.counters.served++
		s.counters.served++
		s.metrics.ObserveServed(engineLabel(g.id))
		return winner.c.i
	}
	// No thread head is dispatchable — serve the OLDEST anonymous head (FCFS pass-through:
	// anonymous traffic is never tracked, never seated, never starved).
	fcfs := -1
	for i, h := range heads {
		if h.Thread != "" && len(h.Chains) > 0 {
			continue // a thread head that could be costed is not this pass's business
		}
		if fcfs < 0 || h.Arrival.Before(heads[fcfs].Arrival) {
			fcfs = i
		}
	}
	if fcfs >= 0 {
		// the pass-through's turn is a request like any other for the queue-wait histogram; it has
		// no engine, so it contributes nothing to the per-engine cache counters
		s.metrics.ObserveQueueWait(queueWaitUntracked, nonNegative(now.Sub(heads[fcfs].Arrival)))
	}
	return fcfs
}

// sendVictimsFor (roomVictims) sends out, for one room-held head, quantum-complete members that are
// between turns (not in flight, not exiting), oldest dispatch first, while the blocks already sent out
// for this head are below its write. It reports whether it sent anyone (the caller re-evaluates).
func (s *Scheduler) sendVictimsFor(g *engineGroup, head *waiter, need int, now time.Time) bool {
	sent := false
	for head.victimBlocks < need {
		var best *thread
		for _, m := range g.threads {
			if m.id == head.id || g.index.Exiting(m.id) {
				continue
			}
			if m.busy() || m.busyPeriods < s.cfg.Quantum {
				continue
			}
			if best == nil || touchedAt(m).Before(touchedAt(best)) ||
				(touchedAt(m).Equal(touchedAt(best)) && m.id < best.id) {
				best = m
			}
		}
		if best == nil {
			break
		}
		head.victimBlocks += g.index.ChargedBlocks(best.id)
		s.counters.headVictims++
		s.exit(g, best, "quantum-head", now)
		// BEHIND THE HEAD IT LEFT FOR, in either queue order: its context is still in the tier, so its
		// write is small and — ahead of the head — it would re-seat at once with a fresh quantum, leaving
		// the head to wait with its victims spent (newcomerLess orders returners by the same entry key)
		if w, ok := s.waiters[best.id]; ok && !entryKey(w).After(entryKey(head)) {
			w.floor = entryKey(head).Add(time.Nanosecond)
		}
		sent = true
	}
	return sent
}

// quantumDone reports whether a seated member has completed its quantum (the rotation's own test).
func (s *Scheduler) quantumDone(g *engineGroup, id string) bool {
	m := g.threads[id]
	return m != nil && m.busyPeriods >= s.cfg.Quantum
}

// gpuHolds is the GPU side's one question: does this seated head have to wait for the GPU? Only when
// the seats can outgrow the GPU (a CPU tier) — without one every seat fits the GPU by construction and
// nothing is held — and only while something is running: with nothing running every head fits (one
// request is bounded by the engine's max-model-len, which the engine itself sizes to fit its KV), and
// a head that did not would otherwise wait forever.
func (s *Scheduler) gpuHolds(g *engineGroup, h Head) bool {
	if g.budgetBlocks <= g.runBudgetBlocks {
		return false
	}
	running := g.index.RunningBlocks()
	return running > 0 && running+g.index.RunCost(h.Chains) > g.runBudgetBlocks
}

// queuedPerSeat is dispatch's engine score: the fraction of this engine's SEATED threads that have
// a head waiting right now.
func (s *Scheduler) queuedPerSeat(g *engineGroup) float64 {
	seats := len(g.threads)
	if seats <= 0 {
		seats = 1
	}
	queued := 0
	for _, m := range g.threads {
		if !m.waitingSince.IsZero() {
			queued++
		}
	}
	return float64(queued) / float64(seats)
}

// seatWaiters is the admission loop: hand the shared queue's head to the engine admission chooses,
// until nothing more can be seated.
func (s *Scheduler) seatWaiters(now time.Time) {
	if len(s.waiters) == 0 {
		return
	}
	if s.cfg.ClaimOrder != "" {
		s.seatWaitersClaims(now) // one blocked head per engine (claims.go)
		return
	}
	budget := len(s.waiters)
	for _, g := range s.activeGroups() {
		budget += len(g.threads)
	}
	// THE ROOM GATE's rotation is rationed: at most ONE member leaves per pass to make ROOM (budget-
	// driven exits are not counted here), and only when its leaving makes room.
	roomExitDone := false
	for ; budget > 0; budget-- {
		head := s.headWaiter()
		if head == nil {
			return
		}
		cand := s.seatEngine(head, now)
		if cand == nil || cand.g == nil {
			// nothing to do this pass.
			if engine, held := s.coldValveHeldOn(head); held {
				s.metrics.ObserveColdValveHeld(engineLabel(engine))
			}
			if cand != nil && cand.roomHeld {
				s.noteRoomHold(head, cand.heldOn, cand.writeBlocks, now)
			}
			return
		}
		if cand.fits {
			// ONE number, one moment: the fit test the chooser just ran and the seat's own cost are the
			// same computation inside the same critical section, so TrySeat can only reject a head the
			// chooser admitted if the two disagree — and then the loop must STOP, not re-pick the same
			// head until the budget runs out under the scheduler's mutex.
			if !s.seat(cand.g, head, cand.costTokens, now) {
				return
			}
			s.notePlacement(cand, head, now)
			s.afterSeat(cand, head, now)
			continue
		}
		// Nothing fits BY BUDGET on the chosen engine — or (roomGate) its tier has no room for the
		// head's write: eviction is the only way such a head ever runs, and it is demand-driven (a head
		// is waiting right now).
		if s.cfg.FairRotation {
			// FAIR ROTATION (fair.go): the budget takes the fair victim; the room takes only the member
			// actually in the way, and only if it may leave — otherwise the head waits
			if s.fairStep(cand, head, now) {
				continue
			}
			if cand.roomHeld {
				s.noteRoomHold(head, cand.g.id, cand.writeBlocks, now)
			}
			return
		}
		if cand.roomHeld && s.cfg.RoomVictims {
			// THE HEAD-DRIVEN BINDING QUANTUM: send out quantum-complete members (between turns, oldest
			// dispatch first) for THIS head, up to its write; then re-evaluate it (their blocks may
			// already be room) — and if still held, wait: their blocks sink while they are not served.
			if s.sendVictimsFor(cand.g, head, cand.writeBlocks, now) {
				continue
			}
			s.noteRoomHold(head, cand.g.id, cand.writeBlocks, now)
			return
		}
		reason, victim := s.rotationVictim(cand.g, now)
		if victim == nil {
			if cand.roomHeld {
				s.noteRoomHold(head, cand.g.id, cand.writeBlocks, now)
			}
			return // this engine can free nothing; another pass will re-evaluate
		}
		if cand.roomHeld {
			// THE ROOM-ROTATION GUARD: a member leaves for ROOM only if its blocks would make room (a busy
			// member at the eviction end — a long decode — makes every rotation behind it useless), and
			// at most one per pass.
			// roomDisplace: no room-driven rotation — the eligible members' blocks already count as room,
			// and a seat removes exactly the ones it displaces
			if s.cfg.RoomDisplace || roomExitDone || !s.roomGrowsWithout(cand.g, head, victim, cand.writeBlocks) {
				s.noteRoomHold(head, cand.g.id, cand.writeBlocks, now)
				return
			}
			roomExitDone = true
			s.counters.roomRotations++
			s.metrics.ObserveRoomRotation(engineLabel(cand.g.id))
		}
		// NOTE: a rotation victim is never in flight — the tenure rule refuses in-flight threads — so
		// there is no mid-flight exit to handle here; that class lives in budgetVictim (eviction.go),
		// which does reach running threads.
		s.exit(cand.g, victim, reason, now)
		if !s.cfg.NewcomersFirst {
			// THE ROTATION MUST SERVE THE HEAD THAT ASKED FOR IT. exit re-queues a victim with a queued
			// turn at its ORIGINAL waitingSince; in a plain oldest-first queue that can be older than the
			// head, and the victim would re-seat at once with a fresh quantum while the head gains nothing.
			// It keeps its place ahead of every later waiter, but behind this head.
			// The FLOOR (not since: syncQueue lowers since back to the true arrival on the next pass) holds
			// across passes until the victim seats, and since stays the true arrival for the wait metrics.
			if w, ok := s.waiters[victim.id]; ok && !entryKey(w).After(entryKey(head)) {
				w.floor = entryKey(head).Add(time.Nanosecond)
			}
		}
	}
}

// observeTierPrediction books, for one dispatched turn, the prompt tokens the group's own tier index
// predicts the engine's tier holds — read BEFORE the turn's touch; for the first turn after a seat
// that recorded the chain, the read the seat took before its record — next to the prompt tokens, so
// tier_predicted_cached / tier_dispatched_prompt is comparable with the engine's own cached share.
func (s *Scheduler) observeTierPrediction(g *engineGroup, m *thread, chains []Chain) {
	var pred, prompt int64
	for _, c := range chains {
		prompt += int64(c.Tokens)
	}
	if m.seatTierPending {
		pred, m.seatTierPending = m.seatTierResident, false
	} else {
		for _, c := range chains {
			pred += min(int64(g.tier.ResidentPrefix(c.Keys))*int64(s.blockSize), int64(c.Tokens))
		}
	}
	s.metrics.ObserveTierPredicted(engineLabel(g.id), pred, prompt)
}

// noteRoomHold books a head the room gate is holding: its hold starts at the first such pass (the
// roomHoldMaxSeconds last resort is measured from it), and the hold is counted ONCE per head, not per
// pass.
func (s *Scheduler) noteRoomHold(w *waiter, engine string, need int, now time.Time) {
	if !w.roomHeldSince.IsZero() {
		return
	}
	w.roomHeldSince = now
	s.counters.roomHeld++
	s.metrics.ObserveRoomHeld(engineLabel(engine))
	// what holds it (a diagnostic, once per hold)
	state := s.roomBlocker(s.groups[engine], w, need)
	s.counters.roomBlocker[state]++
	s.metrics.ObserveRoomBlocker(engineLabel(engine), state)
}

// afterSeat is what a seat leaves in the group's own tier index (ownTierIndex): the thread's tier
// recency starts at the seat, and with roomGate the head's WHOLE chain is recorded now — the write it
// is about to make, reserved before the next head reads the room. The resident prefix the index held
// BEFORE this record is kept for the first dispatch's prediction.
func (s *Scheduler) afterSeat(c *seatChoice, w *waiter, now time.Time) {
	m := c.g.threads[w.id]
	if m == nil {
		return
	}
	m.lastDispatch = now
	if c.roomForced {
		s.counters.roomForced++
		s.metrics.ObserveRoomForced(engineLabel(c.g.id))
	}
	if !w.roomHeldSince.IsZero() {
		// how long the room held this head (from its first held pass; a forced seat's hold may include
		// time it was budget-blocked), by how the hold ended
		outcome := "opened"
		if c.roomForced {
			outcome = "forced"
		}
		s.metrics.ObserveRoomHold(engineLabel(c.g.id), outcome, nonNegative(now.Sub(w.roomHeldSince)))
	}
	if !s.cfg.RoomGate || c.g.tier == nil {
		return
	}
	m.seatTierResident, m.seatTierPending = c.resident, true
	if s.cfg.RoomDisplace {
		c.g.displaced = map[Hash]struct{}{}
	}
	s.recordTier(c.g, w.chains, tierCauseSeat)
	if s.cfg.RoomDisplace {
		s.displace(c.g, w, now)
	}
}

// FCFSPick returns the index of the oldest head, or -1: the pre-capacity pass-through's order.
func FCFSPick(heads []Head) int {
	best := -1
	var bestArrival time.Time
	for i, h := range heads {
		if best < 0 || h.Arrival.Before(bestArrival) {
			best, bestArrival = i, h.Arrival
		}
	}
	return best
}

// queueWaitNew, queueWaitReturner and queueWaitUntracked are the queue-wait kinds: a thread's
// first turn, a later turn, and a head the pass served without seating (anonymous traffic, or a
// thread head with no rendered tokens).
const (
	queueWaitNew       = "new"
	queueWaitReturner  = "returner"
	queueWaitUntracked = "untracked"
)

// nonNegative clamps a duration to zero: a clock that went backwards must not observe a negative
// wait into an exponential histogram.
func nonNegative(d time.Duration) float64 {
	if d < 0 {
		return 0
	}
	return d.Seconds()
}

// observablesFor is one dispatched turn's observability: the queue wait it just served, and how
// many of its prompt tokens the engine is PREDICTED to hold as a resident prefix. It READS the
// index and writes nothing to it, and the caller runs it BEFORE the charge — after the charge the
// prediction would always be the whole prompt.
func (s *Scheduler) observablesFor(g *engineGroup, h Head, now time.Time) dispatchObservables {
	obs := dispatchObservables{queueWait: now.Sub(h.Arrival)}
	if m := g.threads[h.Thread]; m != nil && m.seatObs != nil {
		// the turn that SEATED this thread: its prediction was measured at the seat, before the
		// reservation. Consume it — every later turn measures the index directly.
		obs.predictedCached, obs.promptTokens = m.seatObs.predictedCached, m.seatObs.promptTokens
		m.seatObs = nil
		s.metrics.ObserveQueueWait(queueWaitKind(h), nonNegative(obs.queueWait))
		s.metrics.ObservePredictedCache(engineLabel(g.id), obs.predictedCached, obs.promptTokens)
		return obs
	}
	for _, c := range h.Chains {
		obs.promptTokens += int64(c.Tokens)
		prefix := g.index.residentPrefix(c.Keys)
		cached := int64(prefix * s.cfg.BlockSizeTokens)
		if cached > int64(c.Tokens) {
			cached = int64(c.Tokens) // a partial trailing block is not resident
		}
		obs.predictedCached += cached
	}
	s.metrics.ObserveQueueWait(queueWaitKind(h), nonNegative(obs.queueWait))
	s.metrics.ObservePredictedCache(engineLabel(g.id), obs.predictedCached, obs.promptTokens)
	return obs
}

// queueWaitKind classifies a dispatched head for the queue-wait histogram.
func queueWaitKind(h Head) string {
	if h.Returner {
		return queueWaitReturner
	}
	return queueWaitNew
}

// placementOutcomes are what the CPU-residency index said about the engine a head was seated on:
// the engine whose tier held the most of its prompt, no engine holding any of it, or an engine
// holding less than another did (the warmer one could not take the head this pass: no fit, its cold
// valve, or no eligible victim).
var placementOutcomes = []string{"warmest", "cold-everywhere", "not-warmest"}

// notePlacement books one seat's residency outcome (residency on only: off, nothing is recorded and
// the event stream is the one without it).
func (s *Scheduler) notePlacement(c *seatChoice, w *waiter, now time.Time) {
	if s.residency == nil {
		return
	}
	outcome := "warmest"
	switch {
	case c.bestResident == 0:
		outcome = "cold-everywhere"
	case c.resident < c.bestResident:
		outcome = "not-warmest"
	}
	prompt := PromptTokens(w.chains)
	cold := max(prompt-c.resident, 0)
	s.counters.placements[outcome]++
	if c.bestResident > c.resident {
		s.counters.tokensGivenUp += c.bestResident - c.resident
		s.metrics.ObserveTokensGivenUp(engineLabel(c.g.id), c.bestResident-c.resident)
	}
	s.counters.seatResident += c.resident
	s.counters.seatCold += cold
	s.metrics.ObservePlacement(engineLabel(c.g.id), outcome, c.resident, cold)
	s.recordEvent("PLACE", w.id, fmt.Sprintf("outcome=%s resident=%d best_resident=%d prompt=%d returner=%t",
		outcome, c.resident, c.bestResident, prompt, w.returner), now)
}
