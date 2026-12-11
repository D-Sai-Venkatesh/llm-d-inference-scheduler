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
	"slices"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// A pod serves its waiting requests in this order. The candidate is the
// request of the session served longest ago, its blocks being the closest to
// the eviction end of the pod's cache. Its prompt, beyond what the cache holds,
// is written to the cache when it runs, and evicts as many blocks as do not fit
// in the free room from the eviction end, its own skipped: its danger zone. A
// waiting request on the same pod with a blocks in that zone, a protectable
// one, goes first when that saves more than it costs: when a exceeds b, the
// blocks of the pod's waiting requests in its own danger zone that the
// candidate's write would spare. Several at risk are tried in the same order,
// and the first that passes goes. A request is protectable while its session
// is within its quantum, and any is while no session waits for a seat. Blocks
// are compared with blocks: no constant. The request chosen still goes only
// when it fits on the pod's GPU.

// protectMemo is a pod's last serving choice and what it depends on: the pod's
// cache, whether a session waits for a seat, and the pod's waiting requests in
// order with whether their quantum is done. Pick runs again and again while the
// GPU holds the pod's requests back, with none of these changed; the memo
// spares those passes the danger zones. It changes when the choice is
// computed, never what it is.
type protectMemo struct {
	cacheGeneration uint64
	anyWaiting      bool
	heads           []memoHead
	chosen          int
}

// memoHead is one waiting request in a protectMemo.
type memoHead struct {
	requestID   string
	quantumDone bool
}

// chooseOnPod returns the request of heads, the pod's waiting requests in the
// served-longest-ago order, that the pod serves first. anyWaiting tells whether
// a session waits for a seat. The caller holds g.mu.
func (g *GroupScheduler) chooseOnPod(p *pod, heads []*queueHead, anyWaiting bool) *queueHead {
	g.resizeCacheToCPUTier(p)
	key := make([]memoHead, len(heads))
	for i, h := range heads {
		key[i] = memoHead{requestID: h.requestID, quantumDone: g.quantumDone(h.session)}
	}
	if m := p.protect; m != nil && m.cacheGeneration == p.cacheGeneration && m.anyWaiting == anyWaiting && slices.Equal(m.heads, key) {
		return heads[m.chosen]
	}
	chosen := g.protectFirst(p, heads, anyWaiting)
	p.protect = &protectMemo{cacheGeneration: p.cacheGeneration, anyWaiting: anyWaiting, heads: key, chosen: chosen}
	return heads[chosen]
}

// protectFirst returns the index in heads of the request the pod serves first:
// the first protectable one whose protection saves more than it costs, or 0,
// the candidate. The caller holds g.mu.
func (g *GroupScheduler) protectFirst(p *pod, heads []*queueHead, anyWaiting bool) int {
	dangerOfCandidate := g.dangerZone(p, heads[0])
	if len(dangerOfCandidate) == 0 {
		return 0
	}
	var waitingBlocks map[prefixhash.BlockHash]struct{}
	for j, y := range heads[1:] {
		saved := 0
		for _, blocks := range y.blocks.prompts {
			for _, h := range blocks {
				if _, ok := dangerOfCandidate[h]; ok {
					saved++
				}
			}
		}
		if saved == 0 || (anyWaiting && g.quantumDone(y.session)) {
			continue
		}
		if waitingBlocks == nil {
			waitingBlocks = blockSet(heads...)
		}
		cost := 0
		for h := range g.dangerZone(p, y) {
			_, evictedAnyway := dangerOfCandidate[h]
			if _, waiting := waitingBlocks[h]; waiting && !evictedAnyway {
				cost++
			}
		}
		if saved > cost {
			return j + 1
		}
	}
	return 0
}

// dangerZone returns the blocks of the pod's cache that h's write would evict:
// as many as its uncached blocks exceed the cache's free room, from the
// eviction end, h's own skipped; none when they fit. The caller holds g.mu.
func (g *GroupScheduler) dangerZone(p *pod, h *queueHead) map[prefixhash.BlockHash]struct{} {
	total := 0
	for _, n := range h.blocks.promptTokens {
		total += n
	}
	uncached := total - numCachedPrefixTokens(p.cache, h.blocks.prompts, h.blocks.promptTokens, g.cfg.BlockSizeTokens)
	n := (uncached+g.cfg.BlockSizeTokens-1)/g.cfg.BlockSizeTokens - (p.cache.Cap() - p.cache.Len())
	if n <= 0 {
		return nil
	}
	own := blockSet(h)
	zone := map[prefixhash.BlockHash]struct{}{}
	for _, key := range p.cache.TailKeys(n, func(key prefixhash.BlockHash) bool { _, ok := own[key]; return ok }) {
		zone[key] = struct{}{}
	}
	return zone
}

// blockSet returns the blocks of the heads' prompts as a set.
func blockSet(heads ...*queueHead) map[prefixhash.BlockHash]struct{} {
	set := map[prefixhash.BlockHash]struct{}{}
	for _, h := range heads {
		for _, blocks := range h.blocks.prompts {
			for _, key := range blocks {
				set[key] = struct{}{}
			}
		}
	}
	return set
}
