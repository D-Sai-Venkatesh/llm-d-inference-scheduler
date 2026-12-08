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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// addPromptsToCache inserts a request's prompts into the cache, each one last
// block first, so that a held block implies its whole prefix is held.
func addPromptsToCache(cache *approximateprefix.HashLRU, prompts [][]prefixhash.BlockHash) {
	for _, blocks := range prompts {
		for i := len(blocks) - 1; i >= 0; i-- {
			cache.Add(blocks[i])
		}
	}
}

// numCachedPrefixTokens returns how many tokens of the prompts the cache holds
// as a leading run of blocks. promptTokens[i] is the length of prompt i.
func numCachedPrefixTokens(cache *approximateprefix.HashLRU, prompts [][]prefixhash.BlockHash, promptTokens []int, blockSizeTokens int) int {
	cached := 0
	for i, blocks := range prompts {
		if len(blocks) > 0 {
			cached += min(approximateprefix.RunLength(cache, blocks)*blockSizeTokens, promptTokens[i])
		}
	}
	return cached
}
