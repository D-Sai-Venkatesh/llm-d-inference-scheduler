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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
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

// seatOnBestPod seats t on the best pod, by betterThan, among those where it
// fits. A thread fits on a pod when its blocks, those of the seated threads,
// and their growth stay within the pod's seat budget; a pod with no seated
// thread takes any thread, so that no pod stays idle. With evenOverBudget a
// thread that fits nowhere is seated on the best pod anyway; otherwise it stays
// unseated. It reports whether t is seated. The caller holds g.mu.
func (g *GroupScheduler) seatOnBestPod(t *thread, blocks promptBlocks, evenOverBudget bool) bool {
	total := 0
	for _, n := range blocks.promptTokens {
		total += n
	}
	var bestFit, best podChoice
	for id, p := range g.pods {
		g.resizeCacheToCPUTier(p)
		space := &p.seatedSpace
		c := podChoice{
			pod:            p,
			id:             id.String(),
			uncachedTokens: total - numCachedPrefixTokens(p.cache, blocks.prompts, blocks.promptTokens, g.cfg.BlockSizeTokens),
			freeBlocksAfterSeating: g.maxBlocksForSeatedThreads(p) - space.numBlocksUsedBySeatedThreads() -
				g.numGrowthBlocks(p) - space.numBlocksNotUsedBySeatedThreads(blocks.prompts),
		}
		if c.betterThan(best) {
			best = c
		}
		if (c.freeBlocksAfterSeating >= 0 || len(p.seatedThreads) == 0) && c.betterThan(bestFit) {
			bestFit = c
		}
	}
	if bestFit.pod == nil && evenOverBudget {
		bestFit = best
	}
	if bestFit.pod == nil {
		return false
	}
	t.seat = bestFit.pod
	bestFit.pod.seatedThreads[t] = struct{}{}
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
	t.seat.seatedSpace.replaceThreadBlocks(t.blocksOnSeat, blocks.prompts)
	t.blocksOnSeat = blocks.prompts
}

// seatedSpace is the group's own count of the CPU tier space it promises the
// threads seated on a pod: room for each one's last prompt. It is independent
// of the pod's cache: a thread that leaves its seat releases its space, while
// its blocks stay in the cache until LRU eviction.
type seatedSpace struct {
	// numSeatedThreadsUsingBlock holds, for each block, the number of seated
	// threads whose last prompts include it. A block in two prompts of one
	// request counts twice for that thread; only whether a count is zero
	// matters for the space.
	numSeatedThreadsUsingBlock map[prefixhash.BlockHash]int
}

func newSeatedSpace() seatedSpace {
	return seatedSpace{numSeatedThreadsUsingBlock: map[prefixhash.BlockHash]int{}}
}

// replaceThreadBlocks counts the blocks of a seated thread's new prompts and
// releases those of its old prompts. Old prompt i is compared with new prompt
// i, and the leading blocks they share stay as they are. All counts are added
// before any is released, so a block in both never drops to zero.
func (s *seatedSpace) replaceThreadBlocks(oldPrompts, newPrompts [][]prefixhash.BlockHash) {
	for i, blocks := range newPrompts {
		for _, h := range blocks[numSharedLeadingBlocks(oldPrompts, newPrompts, i):] {
			s.numSeatedThreadsUsingBlock[h]++
		}
	}
	for i, blocks := range oldPrompts {
		for _, h := range blocks[numSharedLeadingBlocks(oldPrompts, newPrompts, i):] {
			s.removeOneSeatedThreadFromBlock(h)
		}
	}
}

// releaseThreadBlocks releases the blocks of a thread that leaves its seat.
func (s *seatedSpace) releaseThreadBlocks(prompts [][]prefixhash.BlockHash) {
	for _, blocks := range prompts {
		for _, h := range blocks {
			s.removeOneSeatedThreadFromBlock(h)
		}
	}
}

func (s *seatedSpace) removeOneSeatedThreadFromBlock(h prefixhash.BlockHash) {
	if s.numSeatedThreadsUsingBlock[h] > 1 {
		s.numSeatedThreadsUsingBlock[h]--
		return
	}
	delete(s.numSeatedThreadsUsingBlock, h)
}

// numBlocksUsedBySeatedThreads is the space the seated threads take, in
// blocks: the blocks used by at least one of them.
func (s *seatedSpace) numBlocksUsedBySeatedThreads() int {
	return len(s.numSeatedThreadsUsingBlock)
}

// numBlocksNotUsedBySeatedThreads returns how many blocks of the prompts no
// seated thread uses yet.
func (s *seatedSpace) numBlocksNotUsedBySeatedThreads(prompts [][]prefixhash.BlockHash) int {
	n := 0
	for _, blocks := range prompts {
		for _, h := range blocks {
			if s.numSeatedThreadsUsingBlock[h] == 0 {
				n++
			}
		}
	}
	return n
}

// numSharedLeadingBlocks returns how many leading blocks prompt i has in common
// in the old and new prompts, zero when either has no prompt i.
func numSharedLeadingBlocks(oldPrompts, newPrompts [][]prefixhash.BlockHash, i int) int {
	if i >= len(oldPrompts) || i >= len(newPrompts) {
		return 0
	}
	n := 0
	for n < len(oldPrompts[i]) && n < len(newPrompts[i]) && oldPrompts[i][n] == newPrompts[i][n] {
		n++
	}
	return n
}
