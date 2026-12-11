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

	"sigs.k8s.io/controller-runtime/pkg/log"
)

// cleanUpIfDue stops counting lost requests and forgets inactive sessions and
// threads, when the cleanup interval has passed since it last did. The caller
// holds g.mu.
func (g *GroupScheduler) cleanUpIfDue(ctx context.Context, now time.Time) {
	if now.Sub(g.lastCleanupAt).Seconds() < g.cfg.CleanupIntervalSeconds {
		return
	}
	g.lastCleanupAt = now
	g.reapLostRequests(ctx, now)
	g.forgetInactive(now)
	g.forgetAbandonedRequests(now)
}

// forgetAbandonedRequests forgets the abandoned requests older than the cleanup
// interval, which flow control has swept from its queues by then: it does so
// every second by default.
func (g *GroupScheduler) forgetAbandonedRequests(now time.Time) {
	for id, at := range g.abandonedRequests {
		if now.Sub(at).Seconds() >= g.cfg.CleanupIntervalSeconds {
			delete(g.abandonedRequests, id)
		}
	}
}

// reapLostRequests stops counting each request that has counted as running for
// the running request timeout: its end was not seen. It counts no completion
// and sets no growth, its output being unknown.
func (g *GroupScheduler) reapLostRequests(ctx context.Context, now time.Time) {
	for id, r := range g.runningRequests {
		if now.Sub(r.dispatchedAt).Seconds() >= g.cfg.RunningRequestTimeoutSeconds {
			g.endRunning(id)
			g.metrics.reapedRequests.Inc()
			log.FromContext(ctx).Info("A request still counted as running after the running request timeout no longer counts",
				"requestID", id)
		}
	}
}

// forgetInactive drops each thread with no seat, nothing waiting and nothing
// running, and no activity for the forget time, at once in an anonymous
// session, and each session left without threads.
func (g *GroupScheduler) forgetInactive(now time.Time) {
	for agentID, s := range g.sessions {
		for threadID, t := range s.threads {
			if t.seat == nil && t.numWaitingRequests == 0 && t.numRunningRequests == 0 &&
				(s.anonymous || now.Sub(t.lastActivityAt).Seconds() >= g.cfg.ForgetAfterSeconds) {
				delete(s.threads, threadID)
			}
		}
		if len(s.threads) == 0 {
			delete(g.sessions, agentID)
		}
	}
}
