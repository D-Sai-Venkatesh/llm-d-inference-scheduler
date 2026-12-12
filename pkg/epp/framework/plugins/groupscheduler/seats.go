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

// Filter sends a request to the pod its GPU space counts on: its thread's
// seat, which Pick chose, or the pod its turn held space on. Candidates that
// are not decode pods pass through. A request the group does not track, a
// prefill call, one without a pod, and one whose pod is not among the
// candidates keep every candidate. The filter runs in every scheduling
// profile, so a profile with no decode pod among its candidates is no sign of
// a problem.
func (g *GroupScheduler) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if request == nil {
		return endpoints
	}
	call, tracked := fwksched.ReadRequestAttribute[trackedCall](request, trackedCallKey)
	if !tracked {
		return endpoints
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	target := g.podOf(request, call)
	if target == nil {
		return endpoints
	}
	out := make([]fwksched.Endpoint, 0, len(endpoints))
	targetFound, decodePodFound := false, false
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		switch {
		case md == nil || !isDecodePod(md):
			out = append(out, ep)
		case g.pods[md.ID] == target:
			out = append(out, ep)
			targetFound = true
		default:
			decodePodFound = true
		}
	}
	if !targetFound {
		if decodePodFound {
			log.FromContext(ctx).V(logutil.DEFAULT).Info("Seat pod is not a candidate, keeping every candidate",
				"seat", target.endpoint.GetMetadata().ID)
		}
		return endpoints
	}
	return out
}

// podOf returns the pod the request's GPU space counts on: the pod of its
// running record, else the pod its turn holds space on, else its thread's
// seat; nil for a prefill call or a request without any. The caller holds g.mu.
func (g *GroupScheduler) podOf(request *fwksched.InferenceRequest, call trackedCall) *pod {
	if call.kind == prefillCall {
		return nil
	}
	if r := g.runningRequests[request.RequestID]; r != nil && r.pod != nil {
		return r.pod
	}
	if h := g.heldTurns[call.turnKey]; h != nil && call.ofHeldTurn && h.space.pod != nil {
		return h.space.pod
	}
	if _, t := g.findOrCreateThread(request); t != nil {
		return t.seat
	}
	return nil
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

// podChoices returns each pod whose sizes are known as a choice for a thread
// with these blocks. The caller holds g.mu.
func (g *GroupScheduler) podChoices(blocks promptBlocks) []podChoice {
	total := 0
	for _, n := range blocks.promptTokens {
		total += n
	}
	choices := make([]podChoice, 0, len(g.pods))
	for id, p := range g.pods {
		if _, cpuTierTokens := g.kvSpaceTokens(p); cpuTierTokens == 0 {
			continue // a pod that has not reported its sizes takes no seats
		}
		g.resizeCacheToCPUTier(p)
		counts := g.countsOn(p, blocks, total)
		choices = append(choices, podChoice{
			pod:            p,
			id:             id.String(),
			uncachedTokens: counts.uncachedTokens,
			freeBlocksAfterSeating: g.maxBlocksForSeatedThreads(p) - p.seatedSpace.numBlocksUsed() -
				g.numReservedGrowthBlocks(p) - counts.numBlocksNotSeated,
		})
	}
	return choices
}

// podChoiceCounts is what podChoices counts for a request's prompts on a pod,
// walking every block, with the generations of the pod's cache and seated
// space it was counted at.
type podChoiceCounts struct {
	cacheGeneration, seatedGeneration  uint64
	uncachedTokens, numBlocksNotSeated int
}

// countsOn returns the counts of the blocks, of total tokens, on p. Pick asks
// for them on every dispatch cycle while they rarely change, so they are kept
// with the blocks and counted again only when the pod's cache or seated space
// has changed. The caller holds g.mu.
func (g *GroupScheduler) countsOn(p *pod, blocks promptBlocks, total int) podChoiceCounts {
	if c, ok := blocks.counts[p]; ok && c.cacheGeneration == p.cacheGeneration && c.seatedGeneration == p.seatedSpace.generation {
		return c
	}
	c := podChoiceCounts{
		cacheGeneration:    p.cacheGeneration,
		seatedGeneration:   p.seatedSpace.generation,
		uncachedTokens:     total - numCachedPrefixTokens(p.cache, blocks.prompts, blocks.promptTokens, g.cfg.BlockSizeTokens),
		numBlocksNotSeated: p.seatedSpace.numBlocksNotUsed(blocks.prompts),
	}
	if blocks.counts != nil {
		blocks.counts[p] = c
	}
	return c
}

// seatOnBestPod seats t on the best pod where it fits, by betterThan, among
// those open takes, and reports whether it did. The caller holds g.mu.
func (g *GroupScheduler) seatOnBestPod(t *thread, blocks promptBlocks, open func(*pod) bool) bool {
	var best podChoice
	for _, c := range g.podChoices(blocks) {
		if open(c.pod) && c.fits() && c.betterThan(best) {
			best = c
		}
	}
	if best.pod == nil {
		return false
	}
	t.seat = best.pod
	best.pod.seatedThreads[t] = struct{}{}
	return true
}

// numGrowthBlocks is the space, in blocks, by which the next prompts of the
// pod's seated threads have grown already: each one's last response.
func (g *GroupScheduler) numGrowthBlocks(p *pod) int {
	n := 0
	for t := range p.seatedThreads {
		n += (t.lastResponseTokens + g.cfg.BlockSizeTokens - 1) / g.cfg.BlockSizeTokens
	}
	return n
}

// numReservedGrowthBlocks is the space, in blocks, that seating keeps for the
// next growth of the pod's seated threads: each one's last growth, or its last
// response when that is larger. A pod is over budget only by numGrowthBlocks,
// so the growth fills this room before a seat is given up for it.
func (g *GroupScheduler) numReservedGrowthBlocks(p *pod) int {
	n := 0
	for t := range p.seatedThreads {
		n += (max(t.lastResponseTokens, t.lastGrowthTokens) + g.cfg.BlockSizeTokens - 1) / g.cfg.BlockSizeTokens
	}
	return n
}

// chargeSeat counts a dispatched request's prompt blocks on its thread's seat,
// in place of the thread's previous ones, and clears the thread's growth,
// which the new prompt includes, once it has measured how much the prompt grew
// since the last one. Charging at dispatch lets the next Pick see the
// space taken.
func (g *GroupScheduler) chargeSeat(t *thread, blocks promptBlocks) {
	tokens := 0
	for _, n := range blocks.promptTokens {
		tokens += n
	}
	if t.lastResponseTokens > 0 && t.lastPromptTokens > 0 {
		t.lastGrowthTokens = max(0, tokens-t.lastPromptTokens)
	}
	t.lastPromptTokens = tokens
	t.lastResponseTokens = 0
	if t.seat == nil {
		return
	}
	t.seat.seatedSpace.replacePrompts(t.blocksOnSeat, blocks.prompts)
	t.blocksOnSeat = blocks.prompts
}
