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
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// seatStep adds or deletes a decode pod, seats agent/thread on seatOn, or
// filters a request of agent/thread over the named candidates and expects the
// named pods back. The filtered request is a dispatched one running on
// runsOn when set, and a dispatched prefill call with prefill.
type seatStep struct {
	addPod     string
	deletePod  string
	seatOn     string
	agent      string
	thread     string
	untracked  bool
	runsOn     string
	prefill    bool
	heldOn     string
	candidates []string
	want       []string
}

func TestFilterSeats(t *testing.T) {
	seat := func(agent, thread, pod string) seatStep {
		return seatStep{agent: agent, thread: thread, seatOn: pod}
	}
	filter := func(agent, thread string, candidates []string, want ...string) seatStep {
		return seatStep{agent: agent, thread: thread, candidates: candidates, want: want}
	}
	both := []string{"p1", "p2"}
	tests := []struct {
		name  string
		steps []seatStep
	}{
		{
			name:  "seated_thread_goes_to_its_seat",
			steps: []seatStep{seat("A", "A", "p1"), filter("A", "A", both, "p1"), filter("A", "A", []string{"p2", "p1"}, "p1")},
		},
		{
			name:  "thread_without_a_seat_keeps_every_candidate",
			steps: []seatStep{filter("A", "A", both, "p1", "p2")},
		},
		{
			name: "request_without_tokens_keeps_every_candidate",
			steps: []seatStep{
				seat("A", "A", "p1"),
				{agent: "A", thread: "A", untracked: true, candidates: both, want: both},
			},
		},
		{
			name:  "seat_not_a_candidate_keeps_every_candidate",
			steps: []seatStep{seat("A", "A", "p1"), filter("A", "A", []string{"p2"}, "p2")},
		},
		{
			name: "deleted_pod_unseats_its_threads",
			steps: []seatStep{
				seat("A", "A", "p1"),
				{deletePod: "p1"},
				{addPod: "p1"},
				filter("A", "A", both, "p1", "p2"),
			},
		},
		{
			name:  "non_decode_pods_pass_through",
			steps: []seatStep{seat("A", "A", "p1"), filter("A", "A", []string{"p1", "p2", "prefill"}, "p1", "prefill")},
		},
		{
			name:  "request_goes_to_the_pod_its_gpu_space_counts_on",
			steps: []seatStep{seat("A", "A", "p1"), {agent: "A", thread: "A", runsOn: "p2", candidates: both, want: []string{"p2"}}},
		},
		{
			name:  "prefill_call_keeps_every_candidate",
			steps: []seatStep{seat("A", "A", "p1"), {agent: "A", thread: "A", prefill: true, candidates: both, want: both}},
		},
		{
			name:  "decode_of_a_held_turn_goes_to_the_pod_holding_its_space",
			steps: []seatStep{seat("A", "A", "p1"), {agent: "A", thread: "A", heldOn: "p2", candidates: both, want: []string{"p2"}}},
		},
		{
			name:  "unknown_decode_pod_is_not_passed",
			steps: []seatStep{seat("A", "A", "p1"), filter("A", "A", []string{"unknown", "p1"}, "p1")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, "")
			pods := map[string]*fwkdl.ModelServer{}
			for _, name := range both {
				pods[name] = newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: pods[name]}))
			}
			candidate := map[string]fwksched.Endpoint{
				"prefill": fwksched.NewEndpoint(newTestEndpoint("prefill", bylabel.RolePrefill, nil).GetMetadata(), nil, nil),
				"unknown": fwksched.NewEndpoint(newTestEndpoint("unknown", "", nil).GetMetadata(), nil, nil),
			}
			for name, ep := range pods {
				candidate[name] = fwksched.NewEndpoint(ep.GetMetadata(), nil, nil)
			}
			for i, s := range tt.steps {
				switch {
				case s.addPod != "":
					pods[s.addPod] = newTestEndpoint(s.addPod, bylabel.RoleDecode, nil)
					require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: pods[s.addPod]}))
				case s.deletePod != "":
					require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: pods[s.deletePod]}))
				case s.seatOn != "":
					_, th := g.findOrCreateThread(newTestRequest(t, g, "seat", s.agent, s.thread, []uint32{1}))
					p := g.pods[pods[s.seatOn].GetMetadata().ID]
					th.seat = p
					p.seatedThreads[th] = struct{}{}
				default:
					var tokens []uint32
					if !s.untracked {
						tokens = []uint32{1}
					}
					in := make([]fwksched.Endpoint, 0, len(s.candidates))
					for _, name := range s.candidates {
						in = append(in, candidate[name])
					}
					request := newTestRequest(t, g, "r", s.agent, s.thread, tokens)
					switch {
					case s.prefill:
						request.PutAttribute(trackedCallKey, trackedCall{kind: prefillCall})
						g.runningRequests["r"] = &runningRequest{kind: prefillCall}
					case s.heldOn != "":
						request.PutAttribute(trackedCallKey, trackedCall{turnKey: "T", ofHeldTurn: true})
						g.heldTurns["T"] = &heldTurn{space: &runningRequest{pod: g.pods[pods[s.heldOn].GetMetadata().ID]}}
					case s.runsOn != "":
						g.runningRequests["r"] = &runningRequest{pod: g.pods[pods[s.runsOn].GetMetadata().ID]}
					}
					got := make([]string, 0, len(s.want))
					for _, ep := range g.Filter(t.Context(), request, in) {
						got = append(got, ep.GetMetadata().ID.Name)
					}
					delete(g.runningRequests, "r")
					delete(g.heldTurns, "T")
					require.Equal(t, s.want, got, "step %d", i)
				}
			}
		})
	}
}

func tokenRange(from, to uint32) []uint32 {
	tokens := make([]uint32, 0, to-from+1)
	for i := from; i <= to; i++ {
		tokens = append(tokens, i)
	}
	return tokens
}

// seatedTokens is a thread seated on a pod: its last prompt and its growth.
type seatedTokens struct {
	tokens             []uint32
	lastResponseTokens int
	lastGrowthTokens   int
}

// TestPlacement runs with 4-token blocks and a 400-token CPU tier: 100 blocks
// per pod, of which 95 are the seat budget.
func TestPlacement(t *testing.T) {
	full := seatedTokens{tokens: tokenRange(201, 560)} // 90 blocks
	tests := []struct {
		name    string
		params  string
		metrics map[string]*fwkdl.Metrics
		cached  map[string][]uint32
		seated  map[string][]seatedTokens
		tokens  []uint32
		want    string
	}{
		{
			// p1 is empty, so it would take any thread if its sizes were known.
			name:    "pod_that_has_not_reported_its_sizes_takes_no_seat",
			params:  `{"blockSizeTokens":4}`,
			metrics: map[string]*fwkdl.Metrics{"p2": {KvCacheMaxTokenCapacity: 400}},
			seated:  map[string][]seatedTokens{"p2": {full}},
			tokens:  tokenRange(1, 40),
		},
		{
			name:   "warm_pod_wins_over_free_space",
			cached: map[string][]uint32{"p1": tokenRange(1, 16)},
			seated: map[string][]seatedTokens{"p1": {{tokens: tokenRange(201, 280)}}},
			tokens: tokenRange(1, 24),
			want:   "p1",
		},
		{
			name:   "cold_thread_goes_to_more_free_space",
			seated: map[string][]seatedTokens{"p1": {{tokens: tokenRange(201, 280)}}},
			tokens: tokenRange(1, 16),
			want:   "p2",
		},
		{
			name:   "tie_goes_to_the_lowest_pod_id",
			tokens: tokenRange(1, 16),
			want:   "p1",
		},
		{
			name:   "warm_pod_without_room_loses_to_a_pod_with_room",
			cached: map[string][]uint32{"p1": tokenRange(1, 16)},
			seated: map[string][]seatedTokens{"p1": {full}},
			tokens: tokenRange(1, 40),
			want:   "p2",
		},
		{
			name:   "thread_that_fits_nowhere_stays_unseated",
			seated: map[string][]seatedTokens{"p1": {full}, "p2": {{tokens: tokenRange(601, 960)}}},
			tokens: tokenRange(1, 40),
		},
		{
			name:   "empty_pod_takes_an_oversized_thread",
			seated: map[string][]seatedTokens{"p1": {{tokens: tokenRange(201, 216)}}},
			tokens: tokenRange(1, 800),
			want:   "p2",
		},
		{
			name: "growth_of_seated_threads_counts",
			seated: map[string][]seatedTokens{
				"p1": {{tokens: tokenRange(201, 520), lastResponseTokens: 40}},
				"p2": {{tokens: tokenRange(601, 920)}},
			},
			tokens: tokenRange(1, 24),
			want:   "p2",
		},
		{
			// p1 keeps 10 blocks for the thread's next growth; with its 1-block
			// response only, p1 would have more room (87 of 95 blocks to 90).
			name: "expected_growth_of_a_thread_between_turns_counts",
			seated: map[string][]seatedTokens{
				"p1": {{tokens: tokenRange(201, 520), lastResponseTokens: 4, lastGrowthTokens: 40}},
				"p2": {{tokens: tokenRange(601, 936)}},
			},
			tokens: tokenRange(1, 24),
			want:   "p2",
		},
		{
			// A running thread grows again when its response comes.
			name: "running_thread_keeps_room_for_its_next_growth",
			seated: map[string][]seatedTokens{
				"p1": {{tokens: tokenRange(201, 520), lastGrowthTokens: 36}},
				"p2": {{tokens: tokenRange(601, 936)}},
			},
			tokens: tokenRange(1, 24),
			want:   "p2",
		},
		{
			name: "response_larger_than_the_last_growth_counts",
			seated: map[string][]seatedTokens{
				"p1": {{tokens: tokenRange(201, 520), lastResponseTokens: 40, lastGrowthTokens: 4}},
				"p2": {{tokens: tokenRange(601, 936)}},
			},
			tokens: tokenRange(1, 24),
			want:   "p2",
		},
		{
			name:   "blocks_shared_with_a_seated_thread_count_once",
			seated: map[string][]seatedTokens{"p1": {{tokens: tokenRange(1, 360)}}, "p2": {{tokens: tokenRange(601, 960)}}},
			tokens: tokenRange(1, 368),
			want:   "p1",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := tt.params
			if params == "" {
				params = `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"cpuTierSpaceFraction":0.95}`
			}
			g := newTestScheduler(t, params)
			blocksOf := func(tokens []uint32) promptBlocks {
				call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "b", "", "", tokens), trackedCallKey)
				require.True(t, ok)
				return call.blocks
			}
			pods := map[string]*pod{}
			for _, name := range []string{"p1", "p2"} {
				ep := newTestEndpoint(name, bylabel.RoleDecode, tt.metrics[name])
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				pods[name] = g.pods[ep.GetMetadata().ID]
				g.resizeCacheToCPUTier(pods[name])
			}
			for name, tokens := range tt.cached {
				addPromptsToCache(pods[name].cache, blocksOf(tokens).prompts)
			}
			for name, threads := range tt.seated {
				p := pods[name]
				for _, st := range threads {
					th := &thread{seat: p, lastResponseTokens: st.lastResponseTokens, lastGrowthTokens: st.lastGrowthTokens, blocksOnSeat: blocksOf(st.tokens).prompts}
					p.seatedThreads[th] = struct{}{}
					p.seatedSpace.replacePrompts(nil, th.blocksOnSeat)
				}
			}
			th := &thread{}
			seated := g.seatOnBestPod(th, blocksOf(tt.tokens), func(*pod) bool { return true })
			got := ""
			if th.seat != nil {
				got = th.seat.endpoint.GetMetadata().ID.Name
			}
			require.Equal(t, tt.want, got)
			require.Equal(t, tt.want != "", seated)
		})
	}
}

// TestPodChoiceCounts checks that the counts podChoices keeps for a request
// follow every change of a pod's cache and seated space: after the change, the
// choices equal those counted afresh.
func TestPodChoiceCounts(t *testing.T) {
	tests := []struct {
		name string
		// seated are the tokens seated on pod p1 before the first call.
		seated []uint32
		// change runs between the two calls, on pod p1.
		change func(g *GroupScheduler, p *pod, blocksOf func([]uint32) promptBlocks)
	}{
		{name: "unchanged_pods_give_the_same_choices", seated: tokenRange(1, 40), change: func(*GroupScheduler, *pod, func([]uint32) promptBlocks) {}},
		{
			name:   "cache_add_lowers_the_uncached_tokens",
			seated: tokenRange(201, 240),
			change: func(g *GroupScheduler, p *pod, blocksOf func([]uint32) promptBlocks) {
				g.addToCache(p, blocksOf(tokenRange(1, 24)).prompts)
			},
		},
		{
			// The seated prompt keeps its size, so only the request's share moves.
			name:   "seat_moved_off_the_shared_blocks_counts_them_again",
			seated: tokenRange(1, 40),
			change: func(_ *GroupScheduler, p *pod, blocksOf func([]uint32) promptBlocks) {
				p.seatedSpace.replacePrompts(blocksOf(tokenRange(1, 40)).prompts, blocksOf(tokenRange(201, 240)).prompts)
			},
		},
		{
			name:   "seat_given_up_frees_the_shared_blocks",
			seated: tokenRange(1, 40),
			change: func(_ *GroupScheduler, p *pod, blocksOf func([]uint32) promptBlocks) {
				p.seatedSpace.releasePrompts(blocksOf(tokenRange(1, 40)).prompts)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"cpuTierSpaceFraction":0.95}`)
			blocksOf := func(tokens []uint32) promptBlocks {
				call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "b", "", "", tokens), trackedCallKey)
				require.True(t, ok)
				return call.blocks
			}
			var p1 *pod
			for _, name := range []string{"p1", "p2"} {
				ep := newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				if name == "p1" {
					p1 = g.pods[ep.GetMetadata().ID]
				}
			}
			p1.seatedSpace.replacePrompts(nil, blocksOf(tt.seated).prompts)
			blocks := blocksOf(tokenRange(1, 24))
			before := g.podChoices(blocks)
			tt.change(g, p1, blocksOf)
			fresh := blocks
			fresh.counts = nil
			after := g.podChoices(fresh)
			require.ElementsMatch(t, after, g.podChoices(blocks))
			if tt.name != "unchanged_pods_give_the_same_choices" {
				require.NotElementsMatch(t, before, after, "the change must move the counts")
			}
		})
	}
}

// TestPodChoiceCountsReused checks that podChoices counts a request's blocks on
// a pod once while the pod's cache and seated space stay as they are: a cache
// change made behind its generation is not seen.
func TestPodChoiceCountsReused(t *testing.T) {
	g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400,"cpuTierSpaceFraction":0.95}`)
	ep := newTestEndpoint("p1", bylabel.RoleDecode, nil)
	require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	p := g.pods[ep.GetMetadata().ID]
	call, ok := fwksched.ReadRequestAttribute[trackedCall](newTestRequest(t, g, "b", "", "", tokenRange(1, 24)), trackedCallKey)
	require.True(t, ok)
	before := g.podChoices(call.blocks)
	addPromptsToCache(p.cache, call.blocks.prompts) // behind the cache's generation
	require.Equal(t, before, g.podChoices(call.blocks))
	fresh := call.blocks
	fresh.counts = nil
	require.NotEqual(t, before, g.podChoices(fresh))
}

// seatOp replaces a thread's blocks with the given prompts, or releases them.
type seatOp struct {
	thread  int
	prompts [][]prefixhash.BlockHash
	release bool
}

func TestBlockSpace(t *testing.T) {
	type blocks = []prefixhash.BlockHash
	tests := []struct {
		name string
		ops  []seatOp
		want map[prefixhash.BlockHash]int
		// notUsed are a request's prompts, of which wantNotUsed blocks the
		// space does not count.
		notUsed     [][]prefixhash.BlockHash
		wantNotUsed int
	}{
		{
			name: "shared_prefix_counts_once",
			ops:  []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3, 4, 5}}}, {thread: 1, prompts: [][]prefixhash.BlockHash{{1, 2, 3, 6, 7}}}},
			want: map[prefixhash.BlockHash]int{1: 2, 2: 2, 3: 2, 4: 1, 5: 1, 6: 1, 7: 1},
		},
		{
			name: "longer_prompt_adds_only_the_tail",
			ops:  []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3}}}, {thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3, 4}}}},
			want: map[prefixhash.BlockHash]int{1: 1, 2: 1, 3: 1, 4: 1},
		},
		{
			name: "prompt_that_does_not_extend_moves_the_count",
			ops:  []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3}}}, {thread: 0, prompts: [][]prefixhash.BlockHash{{1, 9, 10}}}},
			want: map[prefixhash.BlockHash]int{1: 1, 9: 1, 10: 1},
		},
		{
			name: "first_prompt_changes_second_stays",
			ops: []seatOp{
				{thread: 0, prompts: [][]prefixhash.BlockHash{blocks{1, 2, 3}, blocks{7, 8}}},
				{thread: 0, prompts: [][]prefixhash.BlockHash{blocks{1, 5, 6}, blocks{7, 8}}},
			},
			want: map[prefixhash.BlockHash]int{1: 1, 5: 1, 6: 1, 7: 1, 8: 1},
		},
		{
			name:        "block_shared_by_two_prompts_of_a_request_is_not_used_once",
			ops:         []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2}}}},
			want:        map[prefixhash.BlockHash]int{1: 1, 2: 1},
			notUsed:     [][]prefixhash.BlockHash{{1, 3, 4}, {1, 3, 5}},
			wantNotUsed: 3,
		},
		{
			name: "release_keeps_blocks_another_thread_uses",
			ops:  []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3}}}, {thread: 1, prompts: [][]prefixhash.BlockHash{{1, 2, 4}}}, {thread: 0, release: true}},
			want: map[prefixhash.BlockHash]int{1: 1, 2: 1, 4: 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			space := newBlockSpace()
			threads := map[int][][]prefixhash.BlockHash{}
			for _, op := range tt.ops {
				if op.release {
					space.releasePrompts(threads[op.thread])
					delete(threads, op.thread)
					continue
				}
				space.replacePrompts(threads[op.thread], op.prompts)
				threads[op.thread] = op.prompts
			}
			require.Equal(t, tt.want, space.numPromptsUsingBlock)
			if tt.notUsed != nil {
				require.Equal(t, tt.wantNotUsed, space.numBlocksNotUsed(tt.notUsed))
			}
		})
	}
}
