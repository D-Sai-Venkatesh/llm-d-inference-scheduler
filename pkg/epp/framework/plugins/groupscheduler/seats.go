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

// Filter sends a request to its thread's seat, which Pick chose. Candidates
// that are not decode pods pass through. A request the group does not track,
// one without a seat, and one whose seat is not among the candidates keep
// every candidate.
func (g *GroupScheduler) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if request == nil {
		return endpoints
	}
	if _, tracked := fwksched.ReadRequestAttribute[promptBlocks](request, promptBlocksKey); !tracked {
		return endpoints
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	_, t := g.findOrCreateThread(request)
	if t == nil || t.seat == nil {
		return endpoints
	}
	out := make([]fwksched.Endpoint, 0, len(endpoints))
	seatFound := false
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		switch {
		case md == nil || !isDecodePod(md):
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

// podChoice is a pod considered for a thread's seat.
type podChoice struct {
	pod *pod
	id  string
	// uncachedTokens is how many of the thread's prompt tokens the pod's cache
	// does not hold.
	uncachedTokens int
	// freeBlocksAfterSeating is the pod's seat budget left once the thread is
	// seated, negative when the thread does not fit.
	freeBlocksAfterSeating int
}

// betterThan orders seats: the fewest uncached tokens, then the most free
// space after seating, then the lowest pod id.
func (c podChoice) betterThan(o podChoice) bool {
	switch {
	case o.pod == nil:
		return true
	case c.uncachedTokens != o.uncachedTokens:
		return c.uncachedTokens < o.uncachedTokens
	case c.freeBlocksAfterSeating != o.freeBlocksAfterSeating:
		return c.freeBlocksAfterSeating > o.freeBlocksAfterSeating
	default:
		return c.id < o.id
	}
}

// fits reports whether the thread fits on the pod: its blocks, those of the
// seated threads, and their growth stay within the pod's seat budget. A pod
// with no seated thread takes any thread, so that no pod stays idle.
func (c podChoice) fits() bool {
	return c.freeBlocksAfterSeating >= 0 || len(c.pod.seatedThreads) == 0
}

// choosePod returns the best pod for a thread with these blocks, by
// betterThan, among those accept takes and whose sizes are known, or a choice
// with no pod. The caller holds g.mu.
func (g *GroupScheduler) choosePod(blocks promptBlocks, accept func(podChoice) bool) podChoice {
	total := 0
	for _, n := range blocks.promptTokens {
		total += n
	}
	var best podChoice
	for id, p := range g.pods {
		if _, cpuTierTokens := g.kvSpaceTokens(p); cpuTierTokens == 0 {
			continue // a pod that has not reported its sizes takes no seats
		}
		g.resizeCacheToCPUTier(p)
		space := &p.seatedSpace
		c := podChoice{
			pod:            p,
			id:             id.String(),
			uncachedTokens: total - numCachedPrefixTokens(p.cache, blocks.prompts, blocks.promptTokens, g.cfg.BlockSizeTokens),
			freeBlocksAfterSeating: g.maxBlocksForSeatedThreads(p) - space.numBlocksUsed() -
				g.numGrowthBlocks(p) - space.numBlocksNotUsed(blocks.prompts),
		}
		if accept(c) && c.betterThan(best) {
			best = c
		}
	}
	return best
}

// seatOnBestPod seats t on the best pod where it fits. With evenOverBudget a
// thread that fits nowhere is seated on the best pod anyway; otherwise it stays
// unseated. It reports whether t is seated. The caller holds g.mu.
func (g *GroupScheduler) seatOnBestPod(t *thread, blocks promptBlocks, evenOverBudget bool) bool {
	c := g.choosePod(blocks, podChoice.fits)
	if c.pod == nil && evenOverBudget {
		c = g.choosePod(blocks, func(podChoice) bool { return true })
	}
	if c.pod == nil {
		return false
	}
	t.seat = c.pod
	c.pod.seatedThreads[t] = struct{}{}
	return true
}

// numGrowthBlocks is the space, in blocks, by which the next prompts of the
// pod's seated threads are expected to grow: each one's last response.
func (g *GroupScheduler) numGrowthBlocks(p *pod) int {
	n := 0
	for t := range p.seatedThreads {
		n += (t.lastResponseTokens + g.cfg.BlockSizeTokens - 1) / g.cfg.BlockSizeTokens
	}
	return n
}

// chargeSeat counts a dispatched request's prompt blocks on its thread's seat,
// in place of the thread's previous ones, and clears the thread's growth,
// which the new prompt includes. Charging at dispatch lets the next Pick see
// the space taken.
func (g *GroupScheduler) chargeSeat(t *thread, blocks promptBlocks) {
	t.lastResponseTokens = 0
	if t.seat == nil {
		return
	}
	t.seat.seatedSpace.replacePrompts(t.blocksOnSeat, blocks.prompts)
	t.blocksOnSeat = blocks.prompts
}
