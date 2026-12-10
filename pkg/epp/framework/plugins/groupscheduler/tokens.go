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

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// promptBlocksKey is the request attribute holding the request's prompt
// blocks. They are computed before flow control, which admits requests before
// the token producer runs.
var promptBlocksKey = fwkplugin.NewDataKey("prompt-blocks", PluginType)

// promptBlocks is a request's prompts as blocks of blockSizeTokens tokens,
// with each prompt's length in tokens.
type promptBlocks struct {
	prompts      [][]prefixhash.BlockHash
	promptTokens []int
}

// Produces declares the prompt blocks RequestHeader puts on the request for
// Pick, Filter and PreRequest to read back.
func (g *GroupScheduler) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{promptBlocksKey: promptBlocks{}}
}

// RequestHeader computes the request's prompt blocks once, from the token ids
// it carries, and counts the request as waiting on its thread. A request that
// carries none gets no blocks, and the group does not track it.
func (g *GroupScheduler) RequestHeader(ctx context.Context, request *fwksched.InferenceRequest) error {
	if request == nil {
		return nil
	}
	tokens := carriedPromptTokens(request.Body)
	if tokens == nil {
		g.metrics.untrackedRequests.Inc()
		g.warnRequestWithoutTokens.Do(func() {
			log.FromContext(ctx).Info("A request carries no prompt token ids, so the group neither admits nor counts it; " +
				"with a coordinator, set forward_prompt_token_ids and make the EPP trust it. " +
				"Requests with images never carry them")
		})
		return nil
	}
	tokenized := &fwksched.InferenceRequest{
		TargetModel: request.TargetModel,
		Body:        &fwkrequest.InferenceRequestBody{TokenizedRequest: tokens},
	}
	prompts, promptTokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, tokenized, g.cfg.BlockSizeTokens, math.MaxInt)
	request.PutAttribute(promptBlocksKey, promptBlocks{prompts: prompts, promptTokens: promptTokens})
	g.mu.Lock()
	defer g.mu.Unlock()
	if _, t := g.findOrCreateThread(request); t != nil {
		t.numWaitingRequests++
		t.lastActivityAt = g.now()
	}
	return nil
}

// carriedPromptTokens returns the prompt token ids a request carries, as the
// token producer stores them after flow control. It is the one place that
// knows where they are: a body tokenized already, which is used as it is; the
// ids of kv_transfer_params.prompt_token_ids on a text-only chat request, or
// of a token-array completions prompt; or the token ids of a generate request,
// whose image placeholders are used without the images' hashes. The cache salt
// is the request's. It returns nil when the request carries no ids, as a
// coordinator's chat request with images does.
func carriedPromptTokens(body *fwkrequest.InferenceRequestBody) *fwkrequest.TokenizedRequest {
	if body == nil {
		return nil
	}
	var tokens *fwkrequest.TokenizedRequest
	if body.TokenizedRequest != nil {
		copied := *body.TokenizedRequest
		tokens = &copied
	} else {
		ids, _ := tokenproducer.ClientPromptTokenIDs(body)
		if ids == nil && body.Generate != nil && len(body.Generate.TokenIDs) > 0 {
			ids = [][]uint32{body.Generate.TokenIDs}
		}
		if ids == nil {
			return nil
		}
		tokens = fwkrequest.NewTokenizedRequest(ids)
	}
	if tokens.CacheSalt == "" {
		tokens.CacheSalt = tokenproducer.CacheSaltFromBody(body)
	}
	return tokens
}
