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

package runner

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/groupsched"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

// The P/D arm's plugins config (testdata/claims2-pd-plugins.yaml, a byte copy of the experiment repo's
// epp-cm/t2l-q8-lru-strict-claims-pd-2eng-plugins.yaml) loads through the real registry and loader: the
// decider is built after the group it names, the group's Filter is injected into BOTH profiles, and the
// group's P/D startup gate accepts the wiring.
func TestClaims2PDRunConfigLoads(t *testing.T) {
	cfg, err := os.ReadFile("testdata/claims2-pd-plugins.yaml")
	require.NoError(t, err)
	loadClaims2PD(t, cfg, "split")
	// the decider renamed to sort BEFORE the group: only the pluginRef dependency builds the group first
	renamed := strings.ReplaceAll(strings.ReplaceAll(string(cfg), "name: split", "name: asplit"), "prefill: split", "prefill: asplit")
	require.NotEqual(t, string(cfg), renamed)
	loadClaims2PD(t, []byte(renamed), "asplit")
}

func loadClaims2PD(t *testing.T, cfg []byte, deciderName string) {
	t.Helper()
	loader.RegisterFeatureGate(flowcontrol.FeatureGate, false)
	NewRunner().registerInTreePlugins()
	raw, _, err := loader.LoadRawConfig(cfg, logr.Discard())
	require.NoError(t, err)
	handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil },
		fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	loaded, err := loader.InstantiateAndConfigure(raw, handle, logr.Discard())
	require.NoError(t, err)
	before := map[string]bool{}
	for name := range handle.GetAllPluginsWithNames() {
		before[name] = true
	}
	// the runner's next two steps (runner.go, after InstantiateAndConfigure): auto-create the producers
	// the consumers need, then validate and order the data graph
	require.NoError(t, datalayer.CreateMissingDataProducers(context.Background(), fwkplugin.DefaultProducerRegistry, fwkplugin.Registry, handle))
	phases := datalayer.ResolveDataProducerPhases(handle.GetAllPlugins(), loaded.DataProducerPhases)
	_, err = datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins(), datalayer.WithDataProducerPhases(phases))
	require.NoError(t, err, "every consumer's required data has a producer")
	for name, p := range handle.GetAllPluginsWithNames() {
		if !before[name] {
			t.Logf("AUTO-CREATED producer: %s (%s)", name, p.TypedName().Type)
		}
	}

	g, ok := handle.Plugin("group").(*groupsched.GroupScheduler)
	require.True(t, ok)
	d, ok := handle.Plugin(deciderName).(*disagg.GroupSplitPDDecider)
	require.True(t, ok, "the decider was built (after the group it names)")
	require.Equal(t, "group", d.GroupSchedulerName())
	require.NoError(t, g.RegisterDependencies(noopRegistrar{}), "the P/D startup gate accepts the wiring")

	profiles := map[string][]string{}
	for _, p := range raw.SchedulingProfiles {
		for _, ref := range p.Plugins {
			profiles[p.Name] = append(profiles[p.Name], ref.PluginRef)
		}
	}
	require.Contains(t, profiles["decode"], "decode-filter")
	require.Contains(t, profiles["decode"], "group", "the detector's Filter pins the seat in the decode profile")
	require.Contains(t, profiles["prefill"], "prefill-filter")
	require.Contains(t, profiles["prefill"], "group", "and is injected into the prefill profile, where it never removes a prefill pod")
	require.NotContains(t, profiles["decode"], "token-load-scorer", "the decode pick is the seat, not a load score")
}
