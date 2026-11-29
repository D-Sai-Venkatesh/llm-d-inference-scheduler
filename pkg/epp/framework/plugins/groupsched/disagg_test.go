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

package groupsched

// P/D UNDER THE GROUP (disaggregation "cold-entries"): only decode-role endpoints are engines, and the
// ONE request marked for a prefill pod is a seat entry's first release whose local prefill exceeds the
// engine's chunk. Off, nothing of this exists: no mark, no role gate, today's SEAT text.

import (
	"context"
	"encoding/json"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// localChunk is the decode engines' prefill chunk in these tests: 10 blocks of 64 tokens.
const localChunk = 640

// pdConfig is claims2's line (armCConfig: ownTierIndex, fair rotation, cost-fair, valve off, claims) with
// disaggregation on.
func pdConfig() Config {
	cfg := armCConfig(4000, 8, "compute")
	cfg.Disaggregation, cfg.LocalPrefillTokens = DisaggColdEntries, localChunk
	return cfg
}

func pdSched(t *testing.T, cfg Config) *Scheduler {
	t.Helper()
	s, err := NewScheduler(cfg)
	require.NoError(t, err)
	require.NoError(t, s.SetNumBlocksFor("a", 64, 1000))
	s.SetPrefillPods(1) // a dedicated prefill pod is known: splits are possible
	return s
}

// release dispatches one head through the real pass; the request is released, not yet at a pod.
func releaseHead(t *testing.T, s *Scheduler, h Head) {
	t.Helper()
	require.Equal(t, 0, s.Pass([]Head{h}, epoch), "%s must be dispatched", h.ReqID)
}

func finish(s *Scheduler, h Head) {
	s.AtPod(h.ReqID, "", epoch)
	s.FirstChunk(h.ReqID, epoch)
	s.Settle(h.ReqID, "", epoch)
}

func TestDisaggregationConfig(t *testing.T) {
	ok := pdConfig()
	require.NoError(t, ok.validate(), "claims2 + disaggregation is the built line")

	tierless := defaultConfig()
	tierless.ColdValveOff, tierless.Disaggregation, tierless.LocalPrefillTokens = true, DisaggColdEntries, localChunk
	require.NoError(t, tierless.validate(), "no CPU tier: the seated blocks are the whole residency")

	for name, mutate := range map[string]func(*Config){
		"a chunk without disaggregation": func(c *Config) { c.Disaggregation = "" },
		"no chunk":                       func(c *Config) { c.LocalPrefillTokens = 0 },
		"a negative chunk":               func(c *Config) { c.LocalPrefillTokens = -1 },
		"an unknown mode":                func(c *Config) { c.Disaggregation = "always" },
		"the cold valve on": func(c *Config) {
			c.ClaimOrder, c.ColdValveOff = "", false
		},
		"the room gate on": func(c *Config) {
			c.ClaimOrder, c.FairRotation, c.CostFairRotation, c.LeastRecentlyServed = "", false, false, false
			c.RoomGate = true
		},
		"a CPU tier with no residency read": func(c *Config) {
			c.ClaimOrder, c.FairRotation, c.CostFairRotation, c.LeastRecentlyServed = "", false, false, false
			c.OwnTierIndex = false
		},
	} {
		t.Run(name, func(t *testing.T) {
			c := pdConfig()
			mutate(&c)
			require.Error(t, c.validate())
		})
	}
}

// The cold entry's FIRST release carries the mark; the seated thread's next turn does not.
func TestSplitMarksOnlyTheColdEntry(t *testing.T) {
	s := pdSched(t, pdConfig())
	var events []Event
	s.onEvent = func(ev Event) { events = append(events, ev) }

	h0 := headN("t", 0, time.Second, chain("t", 50)) // 3,200 tokens, nothing resident: over the chunk
	releaseHead(t, s, h0)
	split, known := s.SplitOfRequest(h0.ReqID)
	require.True(t, known)
	require.True(t, split, "a cold first turn over the chunk is prefilled on a prefill pod")
	finish(s, h0)
	_, known = s.SplitOfRequest(h0.ReqID)
	require.False(t, known, "a settled request is no longer tracked")

	h1 := headN("t", 1, time.Second, chain("t", 70)) // the seated thread's next turn: 20 new blocks
	releaseHead(t, s, h1)
	split, known = s.SplitOfRequest(h1.ReqID)
	require.True(t, known)
	require.False(t, split, "a later turn of a seated thread prefills where its KV is")
	finish(s, h1)

	var seats []string
	for _, ev := range events {
		if ev.Kind == "SEAT" {
			seats = append(seats, ev.Detail)
		}
	}
	require.Len(t, seats, 1, "one entry")
	require.Contains(t, seats[0], "split=true verdict=split local_tokens=3200 tier_only_tokens=0 req=t#0")
}

func TestSplitNeedsMoreThanOneChunk(t *testing.T) {
	s := pdSched(t, pdConfig())
	small := headN("s", 0, time.Second, chain("s", 10)) // exactly the chunk: stays local
	releaseHead(t, s, small)
	split, known := s.SplitOfRequest(small.ReqID)
	require.True(t, known)
	require.False(t, split, "an entry that fits one prefill chunk stays local")
	finish(s, small)

	big := headN("b", 0, time.Second, chain("b", 11)) // one block over
	releaseHead(t, s, big)
	split, _ = s.SplitOfRequest(big.ReqID)
	require.True(t, split)
}

// The CPU tier's resident prefix is discounted: the verdict reads what the engine would REALLY prefill.
func TestSplitDiscountsTheTierResidentPrefix(t *testing.T) {
	for _, c := range []struct {
		id    string
		ch    []Chain
		split bool
		want  string
	}{
		{"whole", chain("r", 50), false, "local_tokens=0 tier_only_tokens=3200"},
		{"mostly", chainWithPrefix("r", 45, "mostly", 5), false, "local_tokens=320 tier_only_tokens=2880"},
		// over the chunk, but a split would recompute 30 resident blocks to save 20: local
		{"partly", chainWithPrefix("r", 30, "partly", 20), false, "verdict=local local_tokens=1280 tier_only_tokens=1920"},
		// over the chunk, and it saves more than it wastes: split
		{"barely", chainWithPrefix("r", 5, "barely", 20), true, "verdict=split local_tokens=1280 tier_only_tokens=320"},
		// a tie splits: the saving is not smaller than the waste
		{"tie", chainWithPrefix("r", 20, "tie", 20), true, "verdict=split local_tokens=1280 tier_only_tokens=1280"},
	} {
		t.Run(c.id, func(t *testing.T) {
			s := pdSched(t, pdConfig())                             // fresh: no earlier seat holds r's blocks on the GPU
			s.SetResidency(residentOn(map[string]string{"r": "a"})) // "r"'s keys are on a's tier
			var detail string
			s.onEvent = func(ev Event) {
				if ev.Kind == "SEAT" {
					detail = ev.Detail
				}
			}
			h := Head{Thread: c.id, ReqID: c.id + "#0", Arrival: epoch.Add(-time.Second), Chains: c.ch, Returner: true}
			releaseHead(t, s, h)
			split, known := s.SplitOfRequest(h.ReqID)
			require.True(t, known)
			require.Equal(t, c.split, split)
			require.Contains(t, detail, c.want)
		})
	}
}

// With no CPU tier, the seated blocks are the residency: a newcomer sharing a seated prefix stays local.
func TestSplitDiscountsTheSeatedPrefix(t *testing.T) {
	cfg := defaultConfig()
	cfg.ColdValveOff, cfg.Disaggregation, cfg.LocalPrefillTokens = true, DisaggColdEntries, localChunk
	s := pdSched(t, cfg)
	p := headN("p", 0, time.Second, chain("p", 50))
	releaseHead(t, s, p)
	s.AtPod(p.ReqID, "", epoch) // p stays seated and in flight: its blocks are on the engine
	q := Head{Thread: "q", ReqID: "q#0", Arrival: epoch.Add(-time.Second), Chains: chainWithPrefix("p", 48, "q", 2)}
	releaseHead(t, s, q)
	split, known := s.SplitOfRequest(q.ReqID)
	require.True(t, known)
	require.False(t, split, "2 new blocks behind a seated 48-block prefix fit one chunk")
}

// A retried entry keeps its mark through the re-release.
func TestSplitSurvivesARetry(t *testing.T) {
	s := pdSched(t, pdConfig())
	h := headN("t", 0, time.Second, chain("t", 50))
	releaseHead(t, s, h)
	s.mu.Lock()
	m := s.groupOf("t").threads["t"]
	s.release(m, h.ReqID, h.Chains, epoch, dispatchObservables{})
	s.mu.Unlock()
	split, known := s.SplitOfRequest(h.ReqID)
	require.True(t, known)
	require.True(t, split)
}

// Off: no mark, and the SEAT event is today's text.
func TestDisaggregationOffIsToday(t *testing.T) {
	s := pdSched(t, armCConfig(4000, 8, "compute"))
	var seats []string
	s.onEvent = func(ev Event) {
		if ev.Kind == "SEAT" {
			seats = append(seats, ev.Detail)
		}
	}
	h := headN("t", 0, time.Second, chain("t", 50))
	releaseHead(t, s, h)
	split, known := s.SplitOfRequest(h.ReqID)
	require.True(t, known)
	require.False(t, split)
	require.Len(t, seats, 1)
	require.NotContains(t, seats[0], "split=")
	require.NotContains(t, seats[0], "local_tokens=")
}

// ---- the plugin side: the role gate, the prefill profile's pass-through, the startup gate ----

func pdPlugin(t *testing.T, on bool) *GroupScheduler {
	t.Helper()
	params := `{"ownTierIndex":true,"tierCapacityTokens":256000,"fairRotation":true,"costFairRotation":true,"coldValveOff":true,"claimOrder":"compute","roomHoldMaxSeconds":0`
	if on {
		params += `,"disaggregation":"cold-entries","localPrefillTokens":8192`
	}
	params += `}`
	p, err := Factory("group", json.NewDecoder(strings.NewReader(params)), testutils.NewTestHandle(t.Context()))
	require.NoError(t, err)
	return p.(*GroupScheduler)
}

func roleEndpoint(name, role string) *fwkdl.ModelServer {
	md := &fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "ns", Name: name}, Labels: map[string]string{}}
	if role != "" {
		md.Labels[bylabel.RoleLabel] = role
	}
	return fwkdl.NewEndpoint(md, nil)
}

func add(t *testing.T, gs *GroupScheduler, eps ...*fwkdl.ModelServer) {
	t.Helper()
	for _, e := range eps {
		require.NoError(t, gs.Extract(context.Background(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: e}))
	}
}

func TestRoleGateKnowsOnlyDecodeEndpoints(t *testing.T) {
	eps := []*fwkdl.ModelServer{
		roleEndpoint("plain", ""), roleEndpoint("dec", bylabel.RoleDecode), roleEndpoint("both", bylabel.RolePrefillDecode),
		roleEndpoint("all", bylabel.RoleEncodePrefillDecode), roleEndpoint("pre", bylabel.RolePrefill),
		roleEndpoint("enc", bylabel.RoleEncode), roleEndpoint("encpre", bylabel.RoleEncodePrefill),
	}
	on := pdPlugin(t, true)
	add(t, on, eps...)
	require.Equal(t, []string{"ns/all", "ns/both", "ns/dec", "ns/plain"}, on.knownEndpoints(),
		"exactly the decode-filter's set: a prefill pod never becomes an engine")

	off := pdPlugin(t, false)
	add(t, off, eps...)
	require.Len(t, off.knownEndpoints(), len(eps), "off: every endpoint, as today")
}

// handlerStub is a disagg-profile-handler as the startup gate sees one: its prefill decider's name.
type handlerStub struct {
	stubPlugin
	decider string
}

func (h *handlerStub) PrefillDeciderName() string { return h.decider }

// deciderStub is a decider-typed plugin naming a group scheduler, as the startup gate sees one.
type deciderStub struct {
	stubPlugin
	group string
}

func (d *deciderStub) GroupSchedulerName() string { return d.group }

func TestDisaggregationStartupGate(t *testing.T) {
	handlerFor := func(decider string) *handlerStub {
		return &handlerStub{stubPlugin: stubPlugin{tn: fwkplugin.TypedName{Type: disagg.DisaggProfileHandlerType, Name: "pd"}}, decider: decider}
	}
	handler := handlerFor("split")
	decider := func(group string) *deciderStub {
		return &deciderStub{stubPlugin: stubPlugin{tn: fwkplugin.TypedName{Type: disagg.GroupSplitPDDeciderPluginType, Name: "split"}}, group: group}
	}
	t.Run("handler and a decider naming this plugin pass", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("pd", handler)
		gs.handle.AddPlugin("split", decider("group"))
		require.NoError(t, gs.validateDisaggregation())
	})
	t.Run("a handler whose prefill decider is another is refused", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("pd", handlerFor("prefix"))
		gs.handle.AddPlugin("split", decider("group"))
		require.ErrorContains(t, gs.validateDisaggregation(), "prefill decider")
	})
	t.Run("no decider is refused", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("pd", handler)
		require.ErrorContains(t, gs.validateDisaggregation(), disagg.GroupSplitPDDeciderPluginType)
	})
	t.Run("a decider naming another group is refused", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("pd", handler)
		gs.handle.AddPlugin("split", decider("other"))
		require.Error(t, gs.validateDisaggregation())
	})
	t.Run("no profile handler is refused", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("split", decider("group"))
		require.ErrorContains(t, gs.validateDisaggregation(), disagg.DisaggProfileHandlerType)
	})
	t.Run("off: nothing is required", func(t *testing.T) {
		require.NoError(t, pdPlugin(t, false).validateDisaggregation())
	})
	t.Run("the real decider behind the real handler pass", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("group", gs)
		built, err := disagg.GroupSplitPDDeciderPluginFactory("split", json.NewDecoder(strings.NewReader(`{"groupScheduler":"group"}`)), gs.handle)
		require.NoError(t, err)
		gs.handle.AddPlugin("split", built)
		h, err := disagg.HandlerFactory("pd", json.NewDecoder(strings.NewReader(`{"deciders":{"prefill":"split"}}`)), gs.handle)
		require.NoError(t, err)
		gs.handle.AddPlugin("pd", h)
		require.NoError(t, gs.validateDisaggregation())
	})
}

// The metric surface: the P/D series exist only when disaggregation is on.
func TestDisaggMetricsOnlyWhenOn(t *testing.T) {
	require.False(t, pdPlugin(t, false).metrics.disagg)
	require.True(t, pdPlugin(t, true).metrics.disagg)
}

// With a tier, the GPU-seated prefix counts too: a newcomer behind a seated prefix the tier does not
// (yet) hold stays local.
func TestSplitDiscountsTheSeatedPrefixWithATier(t *testing.T) {
	s := pdSched(t, pdConfig())
	s.SetResidency(func(_ []Hash, engines []string) []int { return make([]int, len(engines)) }) // the tier holds nothing
	p := headN("p", 0, time.Second, chain("p", 50))
	releaseHead(t, s, p)
	s.AtPod(p.ReqID, "", epoch)
	q := Head{Thread: "q", ReqID: "q#0", Arrival: epoch.Add(-time.Second), Chains: chainWithPrefix("p", 48, "q", 2)}
	releaseHead(t, s, q)
	split, known := s.SplitOfRequest(q.ReqID)
	require.True(t, known)
	require.False(t, split, "2 new blocks behind a seated 48-block prefix: the tier's empty read does not make it cold")
}

// No dedicated prefill pod known: an entry that would split stays local (a split would fail its request).
func TestSplitNeedsAPrefillPod(t *testing.T) {
	s := pdSched(t, pdConfig())
	s.SetPrefillPods(0)
	var seats []string
	s.onEvent = func(ev Event) {
		if ev.Kind == "SEAT" {
			seats = append(seats, ev.Detail)
		}
	}
	h := headN("t", 0, time.Second, chain("t", 50))
	releaseHead(t, s, h)
	split, _ := s.SplitOfRequest(h.ReqID)
	require.False(t, split)
	require.Contains(t, seats[0], "split=false verdict=no-prefill")
	finish(s, h)

	s.SetPrefillPods(2)
	u := headN("u", 0, time.Second, chain("u", 50))
	releaseHead(t, s, u)
	split, _ = s.SplitOfRequest(u.ReqID)
	require.True(t, split)
}

// The mark binds to the head REQUEST the verdict was taken for: another release leaves it, that one takes it.
func TestSplitMarkBindsToTheHeadRequest(t *testing.T) {
	s := pdSched(t, pdConfig())
	h := headN("t", 0, time.Second, chain("t", 50))
	releaseHead(t, s, h)
	s.AtPod(h.ReqID, "", epoch)
	s.mu.Lock()
	m := s.groupOf("t").threads["t"]
	require.Empty(t, m.splitReq, "the marked head was released: the mark moved")
	m.splitReq = "t#9" // a later seat's head that has not been released yet
	s.release(m, "t#8", h.Chains, epoch, dispatchObservables{})
	require.Equal(t, "t#9", m.splitReq, "another request does not take the mark")
	s.release(m, "t#9", h.Chains, epoch, dispatchObservables{})
	require.Empty(t, m.splitReq)
	s.mu.Unlock()
	for id, want := range map[string]bool{"t#8": false, "t#9": true} {
		split, known := s.SplitOfRequest(id)
		require.True(t, known, id)
		require.Equal(t, want, split, id)
	}
}

var pdSuffix = regexp.MustCompile(` split=\S+ verdict=\S+ local_tokens=\d+ tier_only_tokens=\d+ req=\S+`)

// The replay: the P/D marks change no group decision. Every seat, exit and rebind of a split-on run is the
// split-off run's, event for event, once the SEAT lines' P/D suffix is removed; and the workload splits.
func TestDisaggregationReplayChangesNoDecision(t *testing.T) {
	for seed := int64(31); seed <= 34; seed++ {
		run := func(on bool) string {
			cfg := armCConfig(1000, 4, "compute")
			if on {
				cfg.Disaggregation, cfg.LocalPrefillTokens = DisaggColdEntries, localChunk
			}
			s, err := NewScheduler(cfg)
			require.NoError(t, err)
			s.SetPrefillPods(1)
			var out strings.Builder
			driveReplay(t, s, seed, 400, &out, replayOpts{noMoves: true}, nil)
			return out.String()
		}
		off, on := run(false), run(true)
		require.NotContains(t, off, "verdict=")
		require.Contains(t, on, "verdict=split", "seed %d: some entries split", seed)
		require.Contains(t, on, "verdict=local", "seed %d: some entries stay local", seed)
		require.Equal(t, off, pdSuffix.ReplaceAllString(on, ""), "seed %d: the marks change no decision", seed)
	}
}

// The metrics: the verdict labels and token sums, and no P/D series at all when off.
func TestDisaggMetricsCountTheVerdicts(t *testing.T) {
	gs := pdPlugin(t, true)
	reg := prometheus.NewRegistry()
	require.NoError(t, gs.metrics.register(reg))
	require.NoError(t, gs.sched.SetNumBlocksFor("a", 64, 1000))
	gs.sched.SetPrefillPods(1)
	gs.sched.SetResidency(residentOn(map[string]string{"r": "a"}))           // "r"'s keys are on a's tier
	releaseHead(t, gs.sched, headN("big", 0, time.Second, chain("big", 50))) // 3,200 <= 8,192: local
	// 200 blocks, the first 20 on the tier: local 11,520 > 8,192 and > the 1,280 a split recomputes
	huge := Head{Thread: "huge", ReqID: "huge#0", Arrival: epoch.Add(-time.Second), Chains: chainWithPrefix("r", 20, "huge", 180), Returner: true}
	releaseHead(t, gs.sched, huge)
	require.Equal(t, 1.0, testutil.ToFloat64(gs.metrics.disaggEntries.WithLabelValues("a", "new", verdictLocal)))
	require.Equal(t, 1.0, testutil.ToFloat64(gs.metrics.disaggEntries.WithLabelValues("a", "reentry", verdictSplit)))
	require.Equal(t, 0.0, testutil.ToFloat64(gs.metrics.disaggEntries.WithLabelValues("a", "new", verdictSplit)))
	require.Equal(t, 0.0, testutil.ToFloat64(gs.metrics.disaggEntries.WithLabelValues("a", "new", verdictNoPrefill)))
	require.Equal(t, 11520.0, testutil.ToFloat64(gs.metrics.disaggSplitTokens.WithLabelValues("a")), "the local prefill moved")
	require.Equal(t, 12800.0, testutil.ToFloat64(gs.metrics.disaggSplitPrompt.WithLabelValues("a")), "the split entry's whole prompt")

	offGS := pdPlugin(t, false)
	offReg := prometheus.NewRegistry()
	require.NoError(t, offGS.metrics.register(offReg))
	require.NoError(t, offGS.sched.SetNumBlocksFor("a", 64, 1000))
	releaseHead(t, offGS.sched, headN("huge", 0, time.Second, chain("huge", 200)))
	families, err := offReg.Gather()
	require.NoError(t, err)
	require.NotEmpty(t, families)
	for _, f := range families {
		require.NotContains(t, f.GetName(), "disagg", "off: no P/D series is registered")
	}
}

// The decode profile still PINS the seat with disaggregation on (the invariant the whole policy rests on),
// and the prefill candidates are never pinned, whatever the profile order.
func TestFilterWithDisaggregationOn(t *testing.T) {
	gs := pdPlugin(t, true)
	require.NoError(t, gs.sched.SetNumBlocksFor("ns/d1", 64, 1000))
	require.NoError(t, gs.sched.SetNumBlocksFor("ns/d2", 64, 1000))
	releaseHead(t, gs.sched, Head{Thread: "t", ReqID: "r1", Arrival: epoch.Add(-time.Second), Chains: chain("t", 20)})
	seat, ok := gs.sched.SeatEngineOfRequest("r1")
	require.True(t, ok)
	ep := func(name, role string) fwksched.Endpoint {
		return fwksched.NewEndpoint(roleEndpoint(name, role).GetMetadata(), nil, nil)
	}
	keys := func(eps []fwksched.Endpoint) []string {
		var out []string
		for _, e := range eps {
			out = append(out, endpointKey(e.GetMetadata()))
		}
		return out
	}
	ctx := context.Background()
	req := &fwksched.InferenceRequest{RequestID: "r1"}
	d1, d2 := ep("d1", bylabel.RoleDecode), ep("d2", bylabel.RoleDecode)
	p1, p2 := ep("p1", bylabel.RolePrefill), ep("p2", bylabel.RolePrefill)
	mixed := ep("m1", bylabel.RolePrefillDecode)

	require.Equal(t, []string{seat}, keys(gs.Filter(ctx, req, []fwksched.Endpoint{d1, d2})), "the decode profile pins the seat")
	require.Equal(t, []string{"ns/p1", "ns/p2"}, keys(gs.Filter(ctx, req, []fwksched.Endpoint{p1, p2})),
		"the prefill profile, group last: the prefill pods pass")
	require.Equal(t, []string{seat, "ns/p1", "ns/p2"}, keys(gs.Filter(ctx, req, []fwksched.Endpoint{d1, d2, p1, p2})),
		"the prefill profile, group first: the seat and the prefill pods pass (the prefill-filter then drops the seat)")
	seatEP := d1
	if seat == "ns/d2" {
		seatEP = d2
	}
	require.Equal(t, []string{seat, "ns/p1"}, keys(gs.Filter(ctx, req, []fwksched.Endpoint{seatEP, mixed, p1})),
		"with the seat present, a mixed pod that is not the seat is an engine: it is not kept as a prefill candidate")
	require.Equal(t, []string{"ns/m1", "ns/p1"}, keys(gs.Filter(ctx, req, []fwksched.Endpoint{mixed, p1})),
		"with the seat absent everything passes, as without disaggregation (mixed pods are prefill-capable to the prefill-filter: keep roles disjoint)")
	d3 := ep("d3", bylabel.RoleDecode)
	other := ep("d2", bylabel.RoleDecode)
	if seat == "ns/d2" {
		other = ep("d1", bylabel.RoleDecode)
	}
	require.Len(t, gs.Filter(ctx, req, []fwksched.Endpoint{other, d3, p1}), 3,
		"the seat absent (this Filter listed before the decode-filter): everything passes, as without disaggregation")
	unseated := &fwksched.InferenceRequest{RequestID: "nobody"}
	require.Len(t, gs.Filter(ctx, unseated, []fwksched.Endpoint{d1, d2}), 2, "an unseated request passes through")
}

func TestRelabelToPrefillStopsBeingAnEngine(t *testing.T) {
	gs := pdPlugin(t, true)
	add(t, gs, roleEndpoint("flip", bylabel.RoleDecode), roleEndpoint("pre", bylabel.RolePrefill),
		roleEndpoint("encpre", bylabel.RoleEncodePrefill), roleEndpoint("mix", bylabel.RolePrefillDecode))
	require.Equal(t, []string{"ns/flip", "ns/mix"}, gs.knownEndpoints())
	require.Equal(t, 2, gs.sched.prefillPods, "the dedicated prefill pods: prefill and encode-prefill")
	add(t, gs, roleEndpoint("flip", bylabel.RolePrefill))
	require.Equal(t, []string{"ns/mix"}, gs.knownEndpoints(), "a decode pod relabelled prefill is no longer an engine")
	require.Equal(t, 3, gs.sched.prefillPods)
	require.NoError(t, gs.Extract(context.Background(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: roleEndpoint("pre", bylabel.RolePrefill)}))
	require.Equal(t, 2, gs.sched.prefillPods)
	add(t, gs, roleEndpoint("encpre", bylabel.RoleDecode)) // relabelled the other way: an engine, no longer a prefill pod
	require.Equal(t, 1, gs.sched.prefillPods)
	require.Equal(t, []string{"ns/encpre", "ns/mix"}, gs.knownEndpoints())
}

// A prefill endpoint's block size is checked once against this policy's: the KV it computes lands in the
// decode engines' blocks.
func TestPrefillBlockSizeIsChecked(t *testing.T) {
	gs := pdPlugin(t, true)
	good, bad := roleEndpoint("good", bylabel.RolePrefill), roleEndpoint("bad", bylabel.RolePrefill)
	enc := roleEndpoint("enc", bylabel.RoleEncode) // not a prefill pod: never checked, never counted
	add(t, gs, good, bad, enc)
	withBlocks := func(e *fwkdl.ModelServer, size int) fwkdl.Endpoint {
		m := fwkdl.NewMetrics()
		m.CacheBlockSize, m.CacheNumBlocks = size, 1000
		return fwkdl.NewEndpoint(e.GetMetadata(), m)
	}
	for i := 0; i < 3; i++ { // the detector calls this ~once a millisecond: each endpoint is checked once
		gs.learnFromCandidates([]fwkdl.Endpoint{withBlocks(good, gs.cfg.BlockSizeTokens), withBlocks(bad, 32), withBlocks(enc, 32)})
	}
	require.Equal(t, 1, gs.prefillMismatch, "the 32-token prefill endpoint, once")
	require.Empty(t, gs.knownEndpoints(), "and neither becomes an engine")
}

// The role gate holds on every path: even a primary endpoint that is a prefill pod (never the decode
// profile's pick) does not become an engine at PreRequest.
func TestPreRequestNeverLearnsAPrefillPod(t *testing.T) {
	gs := pdPlugin(t, true)
	pre := fwksched.NewEndpoint(roleEndpoint("pre", bylabel.RolePrefill).GetMetadata(), nil, nil)
	result := &fwksched.SchedulingResult{PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{pre}}}}
	require.NoError(t, gs.PreRequest(context.Background(), &fwksched.InferenceRequest{RequestID: "r"}, result))
	require.Empty(t, gs.knownEndpoints())
}

// The CPU-tier prefix beyond the GPU-seated one is the waste: with a seated prefix AND a longer tier
// prefix, the waste is the difference, not the whole tier prefix.
func TestSplitWasteIsTheTierBeyondTheSeated(t *testing.T) {
	s := pdSched(t, pdConfig())
	s.SetResidency(residentOn(map[string]string{"x": "a"})) // x's keys are on a's tier
	var detail string
	s.onEvent = func(ev Event) {
		if ev.Kind == "SEAT" {
			detail = ev.Detail
		}
	}
	sib := headN("sib", 0, time.Second, chain("x", 10)) // a seated thread holds x's first 10 blocks on the GPU
	releaseHead(t, s, sib)
	s.AtPod(sib.ReqID, "", epoch)
	// 50 blocks: 10 GPU-seated, 30 on the tier (incl. those 10), 20 new. local = 20 blocks; the tier beyond the GPU = 20
	h := Head{Thread: "h", ReqID: "h#0", Arrival: epoch.Add(-time.Second), Chains: chainWithPrefix("x", 30, "h", 20), Returner: true}
	releaseHead(t, s, h)
	split, known := s.SplitOfRequest(h.ReqID)
	require.True(t, known)
	require.True(t, split, "the split saves 1,280 and recomputes 1,280 (the tier's 20 blocks beyond the seated 10)")
	require.Contains(t, detail, "verdict=split local_tokens=1280 tier_only_tokens=1280")
}

// A prefill endpoint is checked once it reports its geometry; a delete forgets the check.
func TestPrefillBlockSizeCheckWaitsForGeometry(t *testing.T) {
	gs := pdPlugin(t, true)
	bad := roleEndpoint("bad", bylabel.RolePrefill)
	add(t, gs, bad)
	scrape := func(size int) {
		m := fwkdl.NewMetrics()
		m.CacheBlockSize, m.CacheNumBlocks = size, 1000
		gs.learnFromCandidates([]fwkdl.Endpoint{fwkdl.NewEndpoint(bad.GetMetadata(), m)})
	}
	scrape(0)
	require.Equal(t, 0, gs.prefillMismatch, "no geometry yet: no verdict, and no false mismatch")
	scrape(32)
	require.Equal(t, 1, gs.prefillMismatch)
	require.NoError(t, gs.Extract(context.Background(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: bad}))
	add(t, gs, bad)
	scrape(32)
	require.Equal(t, 2, gs.prefillMismatch, "a re-added endpoint is checked again")
}

// The P/D zero series exist from the engine's first scrape: a verdict never taken reads as 0, not as absent.
func TestDisaggZeroSeries(t *testing.T) {
	gs := pdPlugin(t, true)
	reg := prometheus.NewRegistry()
	require.NoError(t, gs.metrics.register(reg))
	require.NoError(t, gs.sched.SetNumBlocksFor("a", 64, 1000))
	families, err := reg.Gather()
	require.NoError(t, err)
	series := map[string]int{}
	for _, f := range families {
		if strings.Contains(f.GetName(), "disagg") {
			series[f.GetName()] = len(f.GetMetric())
		}
	}
	require.Equal(t, 6, series["llm_d_epp_group_disagg_entries_total"], "2 kinds x 3 verdicts")
	require.Equal(t, 1, series["llm_d_epp_group_disagg_split_local_tokens_total"])
	require.Equal(t, 1, series["llm_d_epp_group_disagg_split_prompt_tokens_total"])
}
