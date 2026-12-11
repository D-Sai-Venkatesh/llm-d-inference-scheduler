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
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// TestMetrics runs with 4-token blocks, a seat budget of 95 blocks and a GPU
// budget of 8000 blocks on one pod, p1.
func TestMetrics(t *testing.T) {
	queued := func(id, agent string, tokens []uint32, arrived int) queuedRequest {
		return queuedRequest{id: id, agent: agent, thread: agent, tokens: tokens, arrived: arrived}
	}
	pick := func(at int, want string, heads ...queuedRequest) trafficStep {
		return trafficStep{at: at, heads: heads, want: want}
	}
	tests := []struct {
		name   string
		params string
		steps  []trafficStep
		// wantCounters holds the counters that are not zero.
		wantCounters map[string]float64
		// wantGauges holds gauges to check, by name and pod.
		wantGauges map[string]float64
	}{
		{
			name:   "admission_and_rotation_for_a_waiter_are_counted",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 360), 0)), {at: 1, ended: "A1"},
				pick(2, "W1", queued("W1", "W", tokenRange(501, 540), 2)),
			},
			wantCounters: map[string]float64{"admissions": 2, "claims": 1, "given_up/quantum_done/waiting_session": 1},
			wantGauges:   map[string]float64{"waiting_sessions": 0},
		},
		{
			name: "idle_seat_given_up_on_an_over_budget_pod_is_counted",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), {at: 1, ended: "A1"},
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), {at: 3, ended: "B1", outputTokens: 40},
				pick(30, ""),
			},
			wantCounters: map[string]float64{"admissions": 2, "given_up/idle_thread/over_budget": 1},
		},
		{
			name: "session_given_up_mid_quantum_on_an_over_budget_pod_is_counted",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), {at: 1, ended: "A1"},
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)), {at: 3, ended: "B1", outputTokens: 40},
				pick(4, ""),
			},
			wantCounters: map[string]float64{"admissions": 2, "given_up/mid_quantum/over_budget": 1},
		},
		{
			name: "claim_is_counted_once_per_pod",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 360), 0)),
				pick(1, "", queued("W1", "W", tokenRange(501, 540), 1), queued("X1", "X", tokenRange(601, 640), 1)),
			},
			wantCounters: map[string]float64{"admissions": 1, "claims": 1},
			wantGauges:   map[string]float64{"waiting_sessions": 2},
		},
		{
			name:   "seat_given_up_for_a_new_thread_is_counted",
			params: `"quantum":1`,
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 200), 0)), {at: 1, ended: "A1"},
				pick(2, "B1", queued("B1", "B", tokenRange(301, 460), 2)),
				pick(3, "B-sub1", queuedRequest{id: "B-sub1", agent: "B", thread: "B-sub", tokens: tokenRange(601, 640), arrived: 3}),
			},
			wantCounters: map[string]float64{"admissions": 2, "claims": 1, "given_up/quantum_done/new_thread": 1},
		},
		{
			name:         "request_without_tokens_is_counted",
			steps:        []trafficStep{{at: 0, arrives: &queuedRequest{id: "U1", agent: "U"}}},
			wantCounters: map[string]float64{"untracked": 1},
		},
		{
			name: "request_sent_off_its_seat_is_counted",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 16), 0)), {at: 0, sent: "A1", sentTo: "p1"},
				pick(1, "B1", queued("B1", "B", tokenRange(301, 316), 1)), {at: 1, sent: "B1", sentTo: "p9"},
			},
			wantCounters: map[string]float64{"admissions": 2, "off_seat": 1},
		},
		{
			name:         "request_reaped_after_the_running_request_timeout_is_counted",
			steps:        []trafficStep{pick(0, "A1", queued("A1", "A", tokenRange(1, 16), 0)), pick(9300, "")},
			wantCounters: map[string]float64{"admissions": 1, "reaped": 1},
		},
		{
			name: "expired_hold_is_counted",
			steps: []trafficStep{
				pick(0, "A1", queuedRequest{id: "A1", agent: "A", thread: "A", tokens: tokenRange(1, 16), call: probeCall}),
				{at: 0, sent: "A1", sentTo: "p1"}, {at: 0, abandoned: "A1"}, pick(20, ""),
			},
			wantCounters: map[string]float64{"admissions": 1, "expired_holds": 1},
		},
		{
			name: "encode_call_and_prefill_call_without_held_turn_are_not_counted_untracked",
			steps: []trafficStep{
				{at: 0, arrives: &queuedRequest{id: "E1", agent: "E", call: encodeCall}},
				{at: 0, arrives: &queuedRequest{id: "P1", agent: "P", call: prefillCall}},
			},
			wantCounters: map[string]float64{},
		},
		{
			name: "waiting_sessions_is_reported_when_a_held_turn_call_goes",
			steps: []trafficStep{
				pick(0, "A1", queuedRequest{id: "A1", agent: "A", thread: "A", tokens: tokenRange(1, 16), call: probeCall, turn: "T"}),
				{at: 0, sent: "A1", sentTo: "p1"}, {at: 0, abandoned: "A1"},
				pick(1, "A2", queued("W1", "W", tokenRange(501, 900), 1),
					queuedRequest{id: "A2", agent: "A", thread: "A", arrived: 1, turn: "T", call: decodeCall}),
			},
			wantCounters: map[string]float64{"admissions": 1},
			wantGauges:   map[string]float64{"waiting_sessions": 1},
		},
		{
			name: "gauges_report_the_pods_and_the_sessions",
			steps: []trafficStep{
				pick(0, "A1", queued("A1", "A", tokenRange(1, 16), 0)), {at: 1, ended: "A1"},
				pick(2, "", queued("W1", "W", tokenRange(501, 900), 2)),
			},
			wantCounters: map[string]float64{"admissions": 1, "claims": 1},
			wantGauges: map[string]float64{
				"seated_blocks{p1}": 4, "seat_budget_blocks{p1}": 95,
				"running_blocks{p1}": 0, "running_budget_blocks{p1}": 8000,
				"seated_threads{p1}": 1, "running_requests{p1}": 0,
				"admitted_sessions": 1, "waiting_sessions": 1,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := []string{`"blockSizeTokens":4`, `"cpuTierSpaceTokens":400`, `"cpuTierSpaceFraction":0.95`, `"gpuSpaceTokens":40000`}
			if tt.params != "" {
				params = append(params, tt.params)
			}
			g := newTestScheduler(t, "{"+strings.Join(params, ",")+"}")
			eps := map[string]*fwkdl.ModelServer{"p1": newTestEndpoint("p1", bylabel.RoleDecode, nil)}
			require.NoError(t, g.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: eps["p1"]}))
			newTestTraffic(t, g).run(tt.steps, eps)

			m := g.metrics
			counters := map[string]float64{
				"admissions":    testutil.ToFloat64(m.admissions),
				"claims":        testutil.ToFloat64(m.claims),
				"untracked":     testutil.ToFloat64(m.untrackedRequests),
				"reaped":        testutil.ToFloat64(m.reapedRequests),
				"off_seat":      testutil.ToFloat64(m.offSeatRequests),
				"expired_holds": testutil.ToFloat64(m.expiredHolds),
			}
			for _, victim := range []string{victimIdleThread, victimQuantumDone, victimMidQuantum} {
				for _, trigger := range []string{triggerWaiting, triggerNewThread, triggerOverBudget} {
					counters["given_up/"+victim+"/"+trigger] = testutil.ToFloat64(m.seatsGivenUp.WithLabelValues(victim, trigger))
				}
			}
			got := map[string]float64{}
			for name, v := range counters {
				if v != 0 {
					got[name] = v
				}
			}
			require.Equal(t, tt.wantCounters, got, "counters")

			reg := prometheus.NewPedanticRegistry()
			reg.MustRegister(m.waitingSessions, m.state)
			families, err := reg.Gather()
			require.NoError(t, err)
			gauges := map[string]float64{}
			for _, f := range families {
				name := strings.TrimPrefix(f.GetName(), "llm_d_epp_group_scheduler_")
				for _, metric := range f.GetMetric() {
					key := name
					for _, l := range metric.GetLabel() {
						if l.GetName() == metricPodLabel {
							key += "{" + l.GetValue() + "}"
						}
					}
					gauges[key] = metric.GetGauge().GetValue()
				}
			}
			for name, want := range tt.wantGauges {
				require.Equal(t, want, gauges[name], name)
			}
		})
	}
}
