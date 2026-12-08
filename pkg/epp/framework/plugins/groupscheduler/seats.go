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

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// Filter sends a tracked request to its thread's seat, seating the thread
// first if it has none. Candidates that are not decode pods pass through. A
// request without an agent id, or whose seat is not among the candidates,
// keeps every candidate.
func (g *GroupScheduler) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if request == nil {
		return endpoints
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	t := g.threadOf(request)
	if t == nil {
		return endpoints
	}
	if t.seat == nil {
		g.placeThread(t, endpoints)
		if t.seat == nil {
			return endpoints
		}
	}
	out := make([]fwksched.Endpoint, 0, len(endpoints))
	seatFound := false
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		switch {
		case md == nil || !decodeCapable(md):
			out = append(out, ep)
		case g.pods[md.ID] == t.seat:
			out = append(out, ep)
			seatFound = true
		}
	}
	if !seatFound {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("Seat pod is not a candidate, keeping every candidate",
			"seat", t.seat.endpoint.GetMetadata().ID)
		return endpoints
	}
	return out
}

// placeThread seats t on the candidate decode pod with the fewest seated
// threads; ties go to the lowest pod id. Candidates the scheduler does not know
// from endpoint events are skipped.
func (g *GroupScheduler) placeThread(t *thread, endpoints []fwksched.Endpoint) {
	var best *pod
	bestID := ""
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		p := g.pods[md.ID]
		if p == nil {
			continue
		}
		id := md.ID.String()
		if best == nil || len(p.threads) < len(best.threads) || (len(p.threads) == len(best.threads) && id < bestID) {
			best, bestID = p, id
		}
	}
	if best != nil {
		t.seat = best
		best.threads[t] = struct{}{}
	}
}
