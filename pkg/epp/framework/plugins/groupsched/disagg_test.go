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
	"strings"
	"testing"
	"time"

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
	require.Contains(t, seats[0], "split=true local_tokens=3200")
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
	s := pdSched(t, pdConfig())
	s.SetResidency(residentOn(map[string]string{"r": "a"})) // "r"'s keys are on a's tier
	var details []string
	s.onEvent = func(ev Event) {
		if ev.Kind == "SEAT" {
			details = append(details, ev.ID+" "+ev.Detail)
		}
	}
	for _, c := range []struct {
		id    string
		ch    []Chain
		split bool
		local string
	}{
		{"whole", chain("r", 50), false, "local_tokens=0"},                            // all resident
		{"mostly", chainWithPrefix("r", 45, "mostly", 5), false, "local_tokens=320"},  // 5 blocks beyond
		{"partly", chainWithPrefix("r", 30, "partly", 20), true, "local_tokens=1280"}, // 20 blocks beyond
	} {
		h := Head{Thread: c.id, ReqID: c.id + "#0", Arrival: epoch.Add(-time.Second), Chains: c.ch, Returner: true}
		releaseHead(t, s, h)
		split, known := s.SplitOfRequest(h.ReqID)
		require.True(t, known, c.id)
		require.Equal(t, c.split, split, c.id)
		finish(s, h)
		require.Contains(t, details[len(details)-1], c.local, c.id)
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

func TestFilterStepsAsideOnThePrefillProfile(t *testing.T) {
	gs := pdPlugin(t, true)
	pre := []fwksched.Endpoint{
		fwksched.NewEndpoint(roleEndpoint("p1", bylabel.RolePrefill).GetMetadata(), nil, nil),
		fwksched.NewEndpoint(roleEndpoint("p2", bylabel.RolePrefill).GetMetadata(), nil, nil),
	}
	req := &fwksched.InferenceRequest{RequestID: "r1"}
	require.Equal(t, pre, gs.Filter(context.Background(), req, pre), "the prefill candidates pass through untouched")
}

// deciderStub is a decider-typed plugin naming a group scheduler, as the startup gate sees one.
type deciderStub struct {
	stubPlugin
	group string
}

func (d *deciderStub) GroupSchedulerName() string { return d.group }

func TestDisaggregationStartupGate(t *testing.T) {
	handler := &stubPlugin{tn: fwkplugin.TypedName{Type: disagg.DisaggProfileHandlerType, Name: "pd"}}
	decider := func(group string) *deciderStub {
		return &deciderStub{stubPlugin: stubPlugin{tn: fwkplugin.TypedName{Type: disagg.GroupSplitPDDeciderPluginType, Name: "split"}}, group: group}
	}
	t.Run("handler and a decider naming this plugin pass", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("pd", handler)
		gs.handle.AddPlugin("split", decider("group"))
		require.NoError(t, gs.validateDisaggregation())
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
	t.Run("the real decider reads this plugin's verdict", func(t *testing.T) {
		gs := pdPlugin(t, true)
		gs.handle.AddPlugin("group", gs)
		built, err := disagg.GroupSplitPDDeciderPluginFactory("split", json.NewDecoder(strings.NewReader(`{"groupScheduler":"group"}`)), gs.handle)
		require.NoError(t, err)
		gs.handle.AddPlugin("split", built)
		gs.handle.AddPlugin("pd", handler)
		require.NoError(t, gs.validateDisaggregation())
	})
}

// The metric surface: the P/D series exist only when disaggregation is on.
func TestDisaggMetricsOnlyWhenOn(t *testing.T) {
	require.False(t, pdPlugin(t, false).metrics.disagg)
	require.True(t, pdPlugin(t, true).metrics.disagg)
}
