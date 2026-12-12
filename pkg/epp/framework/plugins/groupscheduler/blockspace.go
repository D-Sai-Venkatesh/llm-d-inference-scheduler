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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// blockSpace is the KV space a set of prompts takes on a pod, counting each
// block once however many of the prompts include it. A pod keeps two: the CPU
// tier space promised to its seated threads, room for each one's last prompt,
// and the GPU space of the requests running on it. Neither is the pod's cache:
// prompts that leave a space release it, while their blocks stay in the cache
// until LRU eviction.
type blockSpace struct {
	// numPromptsUsingBlock holds, for each block, how many of the counted
	// prompts include it. A block in two prompts of one request counts twice;
	// only whether a count is zero matters for the space.
	numPromptsUsingBlock map[prefixhash.BlockHash]int
	// generation counts the space's changes, for the counts podChoices keeps.
	generation uint64
}

func newBlockSpace() blockSpace {
	return blockSpace{numPromptsUsingBlock: map[prefixhash.BlockHash]int{}}
}

// replacePrompts counts the blocks of new prompts in place of those of old
// ones. Old prompt i is compared with new prompt i, and the leading blocks they
// share stay as they are. All counts are added before any is released, so a
// block in both never drops to zero.
func (s *blockSpace) replacePrompts(oldPrompts, newPrompts [][]prefixhash.BlockHash) {
	s.generation++
	for i, blocks := range newPrompts {
		for _, h := range blocks[numSharedLeadingBlocks(oldPrompts, newPrompts, i):] {
			s.numPromptsUsingBlock[h]++
		}
	}
	for i, blocks := range oldPrompts {
		for _, h := range blocks[numSharedLeadingBlocks(oldPrompts, newPrompts, i):] {
			s.removeOnePromptFromBlock(h)
		}
	}
}

// releasePrompts releases the blocks of prompts that leave the space.
func (s *blockSpace) releasePrompts(prompts [][]prefixhash.BlockHash) {
	s.generation++
	for _, blocks := range prompts {
		for _, h := range blocks {
			s.removeOnePromptFromBlock(h)
		}
	}
}

func (s *blockSpace) removeOnePromptFromBlock(h prefixhash.BlockHash) {
	if s.numPromptsUsingBlock[h] > 1 {
		s.numPromptsUsingBlock[h]--
		return
	}
	delete(s.numPromptsUsingBlock, h)
}

// numBlocksUsed is the space taken, in blocks: the blocks at least one counted
// prompt includes.
func (s *blockSpace) numBlocksUsed() int {
	return len(s.numPromptsUsingBlock)
}

// numBlocksNotUsed returns how many blocks of the prompts the space does not
// count yet, each block once. A prompt's blocks are distinct, since each
// hashes its whole prefix, so only several prompts can share one.
func (s *blockSpace) numBlocksNotUsed(prompts [][]prefixhash.BlockHash) int {
	n := 0
	var counted map[prefixhash.BlockHash]struct{}
	if len(prompts) > 1 {
		counted = map[prefixhash.BlockHash]struct{}{}
	}
	for _, blocks := range prompts {
		for _, h := range blocks {
			if s.numPromptsUsingBlock[h] != 0 {
				continue
			}
			if counted != nil {
				if _, dup := counted[h]; dup {
					continue
				}
				counted[h] = struct{}{}
			}
			n++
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
