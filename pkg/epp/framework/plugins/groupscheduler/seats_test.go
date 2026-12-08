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
			name: "threads_spread_and_stay_on_their_seats",
			steps: []seatStep{
				filter("A", "A", both, "p1"),
				filter("A", "A-sub1", both, "p2"),
				filter("A", "A", both, "p1"),
			},
		},
		{
			name:  "untracked_request_keeps_every_candidate",
			steps: []seatStep{filter("", "", both, "p1", "p2")},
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
