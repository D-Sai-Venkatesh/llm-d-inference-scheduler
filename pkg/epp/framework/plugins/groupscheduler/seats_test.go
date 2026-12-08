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
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// seatStep adds or deletes a decode pod, or filters a request of agent/thread
// over the named candidates and expects the named pods back.
type seatStep struct {
	addPod     string
	deletePod  string
	agent      string
	thread     string
	candidates []string
	want       []string
}

func TestFilterSeats(t *testing.T) {
	filter := func(agent, thread string, candidates []string, want ...string) seatStep {
		return seatStep{agent: agent, thread: thread, candidates: candidates, want: want}
	}
	both := []string{"p1", "p2"}
	tests := []struct {
		name  string
		steps []seatStep
	}{
		{
			name: "thread_stays_on_its_seat",
			steps: []seatStep{
				filter("A", "A", both, "p1"),
				filter("A", "A", []string{"p2", "p1"}, "p1"),
			},
		},
		{
			name:  "request_without_agent_id_is_seated",
			steps: []seatStep{filter("", "", both, "p1")},
		},
		{
			name: "seat_not_a_candidate_keeps_every_candidate_and_the_seat",
			steps: []seatStep{
				filter("A", "A", both, "p1"),
				filter("A", "A", []string{"p2"}, "p2"),
				filter("A", "A", both, "p1"),
			},
		},
		{
			name: "deleted_pod_unseats_its_threads",
			steps: []seatStep{
				filter("A", "A", both, "p1"),
				{deletePod: "p1"},
				filter("A", "A", []string{"p2"}, "p2"),
				{addPod: "p1"},
				filter("A", "A", both, "p2"),
			},
		},
		{
			name:  "non_decode_pods_pass_through",
			steps: []seatStep{filter("A", "A", []string{"p1", "p2", "prefill"}, "p1", "prefill")},
		},
		{
			name:  "unknown_decode_pod_is_neither_seat_nor_passed",
			steps: []seatStep{filter("A", "A", []string{"unknown", "p2"}, "p2")},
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
				default:
					in := make([]fwksched.Endpoint, 0, len(s.candidates))
					for _, name := range s.candidates {
						in = append(in, candidate[name])
					}
					var got []string
					for _, ep := range g.Filter(t.Context(), newTestRequest("r", s.agent, s.thread), in) {
						got = append(got, ep.GetMetadata().ID.Name)
					}
					require.Equal(t, s.want, got, "step %d", i)
				}
			}
		})
	}
}

// placeStep deletes deletePod when it is set. Otherwise it schedules a request
// of agent/thread with the given prompt tokens: Filter over the candidates,
// expecting want, then PreRequest to sentTo when it is set.
type placeStep struct {
	deletePod  string
	agent      string
	thread     string
	tokens     []uint32
	candidates []string
	want       string
	sentTo     string
}

func tokenRange(from, to uint32) []uint32 {
	tokens := make([]uint32, 0, to-from+1)
	for i := from; i <= to; i++ {
		tokens = append(tokens, i)
	}
	return tokens
}

// TestPlacement runs with 4-token blocks and a 400-token CPU tier: 100 blocks,
// of which 95 are the seat budget.
func TestPlacement(t *testing.T) {
	both := []string{"p1", "p2"}
	a, aSub, b := tokenRange(1, 16), tokenRange(1, 24), tokenRange(101, 180)
	tests := []struct {
		name     string
		steps    []placeStep
		wantUsed map[string]int
	}{
		{
			name: "warm_pod_wins_over_free_space",
			steps: []placeStep{
				{agent: "A", thread: "A", tokens: a, candidates: []string{"p1"}, want: "p1", sentTo: "p1"},
				{agent: "B", thread: "B", tokens: b, candidates: []string{"p1"}, want: "p1", sentTo: "p1"},
				{agent: "A", thread: "A-sub1", tokens: aSub, candidates: both, want: "p1"},
			},
			wantUsed: map[string]int{"p1": 24, "p2": 0},
		},
		{
			name: "cold_thread_goes_to_more_free_space",
			steps: []placeStep{
				{agent: "A", thread: "A", tokens: a, candidates: both, want: "p1", sentTo: "p1"},
				{agent: "B", thread: "B", tokens: tokenRange(101, 116), candidates: both, want: "p2"},
			},
			wantUsed: map[string]int{"p1": 4, "p2": 0},
		},
		{
			name:     "tie_goes_to_the_lowest_pod_id",
			steps:    []placeStep{{agent: "A", thread: "A", tokens: a, candidates: []string{"p2", "p1"}, want: "p1"}},
			wantUsed: map[string]int{"p1": 0, "p2": 0},
		},
		{
			name: "shared_blocks_count_once_on_the_seat",
			steps: []placeStep{
				{agent: "A", thread: "A", tokens: a, candidates: both, want: "p1", sentTo: "p1"},
				{agent: "A", thread: "A-sub1", tokens: aSub, candidates: both, want: "p1", sentTo: "p1"},
			},
			wantUsed: map[string]int{"p1": 6, "p2": 0},
		},
		{
			name: "thread_of_a_deleted_pod_is_counted_on_its_new_seat",
			steps: []placeStep{
				{agent: "A", thread: "A", tokens: a, candidates: both, want: "p1", sentTo: "p1"},
				{deletePod: "p1"},
				{agent: "A", thread: "A", tokens: a, candidates: []string{"p2"}, want: "p2", sentTo: "p2"},
			},
			wantUsed: map[string]int{"p2": 4},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newTestScheduler(t, `{"blockSizeTokens":4,"cpuTierSpaceTokens":400}`)
			pods := map[string]*fwkdl.ModelServer{}
			candidate := map[string]fwksched.Endpoint{}
			for _, name := range both {
				pods[name] = newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: pods[name]}))
				candidate[name] = fwksched.NewEndpoint(pods[name].GetMetadata(), nil, nil)
			}
			for i, s := range tt.steps {
				if s.deletePod != "" {
					require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: pods[s.deletePod]}))
					continue
				}
				request := newTestRequest(fmt.Sprintf("r%d", i), s.agent, s.thread)
				request.Body = &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: s.tokens}},
				}}
				in := make([]fwksched.Endpoint, 0, len(s.candidates))
				for _, name := range s.candidates {
					in = append(in, candidate[name])
				}
				got := g.Filter(t.Context(), request, in)
				require.Len(t, got, 1, "step %d", i)
				require.Equal(t, s.want, got[0].GetMetadata().ID.Name, "step %d", i)
				if s.sentTo != "" {
					require.NoError(t, g.PreRequest(t.Context(), request, sentToPod(s.sentTo)))
				}
			}
			used := map[string]int{}
			for id, p := range g.pods {
				used[id.Name] = p.seatedSpace.numBlocksUsedBySeatedThreads()
			}
			require.Equal(t, tt.wantUsed, used)
		})
	}
}

// seatOp replaces a thread's blocks with the given prompts, or releases them.
type seatOp struct {
	thread  int
	prompts [][]prefixhash.BlockHash
	release bool
}

func TestSeatedSpace(t *testing.T) {
	type blocks = []prefixhash.BlockHash
	tests := []struct {
		name string
		ops  []seatOp
		want map[prefixhash.BlockHash]int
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
			name: "release_keeps_blocks_another_thread_uses",
			ops:  []seatOp{{thread: 0, prompts: [][]prefixhash.BlockHash{{1, 2, 3}}}, {thread: 1, prompts: [][]prefixhash.BlockHash{{1, 2, 4}}}, {thread: 0, release: true}},
			want: map[prefixhash.BlockHash]int{1: 1, 2: 1, 4: 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			space := newSeatedSpace()
			threads := map[int][][]prefixhash.BlockHash{}
			for _, op := range tt.ops {
				if op.release {
					space.releaseThreadBlocks(threads[op.thread])
					delete(threads, op.thread)
					continue
				}
				space.replaceThreadBlocks(threads[op.thread], op.prompts)
				threads[op.thread] = op.prompts
			}
			require.Equal(t, tt.want, space.numSeatedThreadsUsingBlock)
		})
	}
}
