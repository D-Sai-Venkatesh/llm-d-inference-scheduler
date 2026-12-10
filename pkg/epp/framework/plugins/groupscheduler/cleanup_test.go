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
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// TestCleanup runs with a forget time of 1 h, a running request timeout of
// 9300 s, and a cleanup every 60 s unless a row sets it. Each step happens at
// second at, as in TestRotation.
func TestCleanup(t *testing.T) {
	queued := func(id, agent string, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokenRange(1, 16), arrived: arrived}
	}
	pick := func(at int, want string, heads ...queuedRequest) rotationStep {
		return rotationStep{at: at, heads: heads, want: want}
	}
	ended := func(at int, id string) rotationStep { return rotationStep{at: at, ended: id} }
	unseated := []rotationStep{pick(0, "A1", queued("A1", "A", 0)), ended(1, "A1"), {at: 2, removePod: "p1"}}
	tests := []struct {
		name   string
		params string
		steps  []rotationStep
		// wantThreads lists the remembered threads as session/thread.
		wantThreads []string
		// wantRunning lists the requests counted as running.
		wantRunning []string
		// wantCompleted is session A's completed requests since it was seated;
		// a reaped request is not one.
		wantCompleted int
	}{
		{
			name:  "session_without_a_seat_is_forgotten_after_the_forget_time",
			steps: append(unseated[:3:3], pick(3602, "")),
		},
		{
			name:          "session_without_a_seat_is_kept_before_the_forget_time",
			steps:         append(unseated[:3:3], pick(3000, "")),
			wantThreads:   []string{"A/A"},
			wantCompleted: 1,
		},
		{
			name:          "seated_session_is_not_forgotten",
			steps:         []rotationStep{pick(0, "A1", queued("A1", "A", 0)), ended(1, "A1"), pick(7200, "")},
			wantThreads:   []string{"A/A"},
			wantCompleted: 1,
		},
		{
			name: "session_with_a_waiting_request_is_not_forgotten",
			steps: append(unseated[:3:3],
				rotationStep{at: 3, arrives: &queuedRequest{id: "A2", agent: "A", thread: "A", tokens: tokenRange(1, 16), arrived: 3}},
				pick(7200, "")),
			wantThreads:   []string{"A/A"},
			wantCompleted: 1,
		},
		{
			name: "thread_without_a_seat_is_forgotten_in_a_session_that_stays",
			steps: []rotationStep{
				pick(0, "A1", queued("A1", "A", 0)),
				pick(1, "A-sub1", queuedRequest{id: "A-sub1", agent: "A", thread: "A-sub", tokens: tokenRange(101, 116), arrived: 1}),
				ended(2, "A-sub1"),
				{at: 3, removePod: "p2"},
				pick(3700, ""),
			},
			wantThreads:   []string{"A/A"},
			wantRunning:   []string{"A1"},
			wantCompleted: 1,
		},
		{
			name:  "request_running_past_the_timeout_stops_counting",
			steps: []rotationStep{pick(0, "A1", queued("A1", "A", 0)), pick(9300, "")},
			// The session stays: it is seated.
			wantThreads: []string{"A/A"},
		},
		{
			name:        "request_running_within_the_timeout_keeps_counting",
			steps:       []rotationStep{pick(0, "A1", queued("A1", "A", 0)), pick(9000, "")},
			wantThreads: []string{"A/A"},
			wantRunning: []string{"A1"},
		},
		{
			name:          "cleanup_waits_for_its_interval",
			params:        `"cleanupIntervalSeconds":600`,
			steps:         append(unseated[:3:3], pick(3550, ""), pick(3700, "")),
			wantThreads:   []string{"A/A"},
			wantCompleted: 1,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := []string{`"blockSizeTokens":4`, `"cpuTierSpaceTokens":400`, `"gpuSpaceTokens":40000`}
			if tt.params != "" {
				params = append(params, tt.params)
			}
			g := newTestScheduler(t, "{"+strings.Join(params, ",")+"}")
			eps := map[string]*fwkdl.ModelServer{}
			for _, name := range []string{"p1", "p2"} {
				eps[name] = newTestEndpoint(name, bylabel.RoleDecode, nil)
				require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps[name]}))
			}
			tr := newTestTraffic(t, g)
			for i, s := range tt.steps {
				tr.at(s.at)
				switch {
				case s.ended != "":
					tr.respond(s.ended, true, 0)
				case s.arrives != nil:
					tr.arrive(*s.arrives)
				case s.removePod != "":
					require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: eps[s.removePod]}))
				default:
					require.Equal(t, s.want, tr.pick(s.heads...), "step %d", i)
				}
			}
			var threads, running []string
			for agentID, s := range g.sessions {
				for threadID := range s.threads {
					threads = append(threads, agentID+"/"+threadID)
				}
			}
			for id := range g.runningRequests {
				running = append(running, id)
			}
			sort.Strings(threads)
			sort.Strings(running)
			require.Equal(t, tt.wantThreads, threads, "threads")
			require.Equal(t, tt.wantRunning, running, "running requests")
			if s := g.sessions["A"]; s != nil {
				require.Equal(t, tt.wantCompleted, s.numCompletedRequestsSinceSeated, "completed requests")
			}
		})
	}
}
