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
	"math"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// Filter sends a request to its thread's seat, seating the thread first if it
// has none. Candidates that are not decode pods pass through. A request whose
// seat is not among the candidates keeps every candidate.
func (g *GroupScheduler) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if request == nil {
		return endpoints
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	t := g.findOrCreateThread(request)
	if t == nil {
		return endpoints
	}
	if t.seat == nil {
		g.seatOnBestPod(ctx, t, request, endpoints)
		if t.seat == nil {
			return endpoints
		}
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

// seatOnBestPod seats t on the candidate decode pod where the request has the
// fewest uncached tokens, then the one with the most CPU tier space left after
// seating it, then the lowest pod id. Candidates the scheduler does not know
// from endpoint events are skipped.
func (g *GroupScheduler) seatOnBestPod(ctx context.Context, t *thread, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) {
	prompts, promptTokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, request, g.cfg.BlockSizeTokens, math.MaxInt)
	total := 0
	for _, n := range promptTokens {
		total += n
	}
	var best *pod
	bestUncached, bestFree, bestID := 0, 0, ""
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		p := g.pods[md.ID]
		if p == nil {
			continue
		}
		g.resizeCacheToCPUTier(p)
		uncached := total - numCachedPrefixTokens(p.cache, prompts, promptTokens, g.cfg.BlockSizeTokens)
		space := &p.seatedSpace
		free := g.maxBlocksForSeatedThreads(p) - space.numBlocksUsedBySeatedThreads() - space.numBlocksNotUsedBySeatedThreads(prompts)
		id := md.ID.String()
		better := best == nil || uncached < bestUncached ||
			uncached == bestUncached && free > bestFree ||
			uncached == bestUncached && free == bestFree && id < bestID
		if better {
			best, bestUncached, bestFree, bestID = p, uncached, free, id
		}
	}
	if best != nil {
		t.seat = best
		best.seatedThreads[t] = struct{}{}
	}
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
