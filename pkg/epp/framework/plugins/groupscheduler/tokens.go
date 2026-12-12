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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// trackedCallKey is the request attribute holding what RequestHeader learns
// about a request the group tracks. It is learned before flow control, which
// admits requests before the token producer runs.
var trackedCallKey = fwkplugin.NewDataKey("tracked-call", PluginType)

// trackedCall is a request the group tracks: a call of a turn whose prompt
// blocks are known.
type trackedCall struct {
	blocks promptBlocks
	kind   callKind
	// turnKey is the request's x-request-id header, which a coordinator sends
	// unchanged on every call of a turn.
	turnKey string
	// ofHeldTurn is set on a call that arrived while its turn held GPU space: it
	// goes at once, and its blocks are those of the turn's probe.
	ofHeldTurn bool
	// seatedOnArrival is set when the call's thread had a seat when it arrived.
	seatedOnArrival bool
}

// promptBlocks is a request's prompts as blocks of blockSizeTokens tokens,
// with each prompt's length in tokens.
type promptBlocks struct {
	prompts      [][]prefixhash.BlockHash
	promptTokens []int
	// counts keeps what podChoices counted for these prompts on each pod. Every
	// copy of the blocks shares it.
	counts map[*pod]podChoiceCounts
}

// Produces declares the tracked call RequestHeader puts on the request for
// Pick, Filter, PreRequest and the queue order to read back.
func (g *GroupScheduler) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{trackedCallKey: trackedCall{}}
}

// RequestHeader learns what the request is and records it as waiting on its
// thread. A prefill or decode call that arrives while its turn holds GPU space
// joins the turn. Any other prefill call, and every encode call, uses no space
// on a decode pod and goes untracked. Any other request is tracked by the
// blocks of the prompt token ids it carries; one that carries none, or that
// has neither an agent id nor an x-request-id header, goes untracked.
func (g *GroupScheduler) RequestHeader(ctx context.Context, request *fwksched.InferenceRequest) error {
	if request == nil {
		return nil
	}
	call := trackedCall{kind: callKindOf(request.Headers), turnKey: request.Headers[reqcommon.RequestIDHeaderKey]}
	if call.kind == encodeCall {
		return nil
	}
	if g.joinHeldTurn(request, call) {
		return nil
	}
	if call.kind == prefillCall {
		g.warnPrefillWithoutHeldTurn.Do(func() {
			log.FromContext(ctx).Info("A prefill call arrived while its turn held no GPU space, so it goes untracked: " +
				"its probe carried no prompt token ids, or the coordinator runs P/D without conditional-decode, " +
				"which the group scheduler requires")
		})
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
	call.blocks.prompts, call.blocks.promptTokens = prefixhash.GetBlockHashesWithPromptTokens(ctx, tokenized, g.cfg.BlockSizeTokens, math.MaxInt)
	call.blocks.counts = map[*pod]podChoiceCounts{}
	g.mu.Lock()
	defer g.mu.Unlock()
	s, t := g.findOrCreateThread(request)
	if t == nil {
		return nil
	}
	call.seatedOnArrival = t.seat != nil
	g.addWaiting(request, s, t, call)
	return nil
}

// joinHeldTurn tracks a prefill or decode call that arrives while its turn
// holds GPU space, with the blocks of the turn's probe, and reports whether it
// did. Only a call of the probe's thread joins: another request that reuses the
// turn key is a turn of its own.
func (g *GroupScheduler) joinHeldTurn(request *fwksched.InferenceRequest, call trackedCall) bool {
	if (call.kind != prefillCall && call.kind != decodeCall) || call.turnKey == "" {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	h := g.heldTurns[call.turnKey]
	if h == nil {
		return false
	}
	s, t := g.findOrCreateThread(request)
	if t != h.space.thread {
		return false
	}
	h.numCallsInFlight++
	h.lastActivityAt = g.now()
	call.blocks = promptBlocks{prompts: h.space.prompts, promptTokens: h.space.promptTokens, counts: map[*pod]podChoiceCounts{}}
	call.ofHeldTurn, call.seatedOnArrival = true, t.seat != nil
	g.addWaiting(request, s, t, call)
	return true
}

// addWaiting records the request as waiting on its thread t of session s, and
// marks it with what was learned. The caller holds g.mu.
func (g *GroupScheduler) addWaiting(request *fwksched.InferenceRequest, s *session, t *thread, call trackedCall) {
	request.PutAttribute(trackedCallKey, call)
	g.waitingRequests[request.RequestID] = &waitingRequest{session: s, thread: t, call: call}
	t.numWaitingRequests++
	t.lastActivityAt = g.now()
}

// removeWaiting forgets the waiting request with this id, and returns it, or
// nil when it is not waiting. The caller holds g.mu.
func (g *GroupScheduler) removeWaiting(requestID string) *waitingRequest {
	w := g.waitingRequests[requestID]
	if w != nil {
		delete(g.waitingRequests, requestID)
		w.thread.numWaitingRequests--
	}
	return w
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
