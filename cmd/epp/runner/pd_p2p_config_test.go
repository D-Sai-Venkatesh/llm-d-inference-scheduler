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
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/groupsched"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

// The three arms of the P/D + P2P experiment (testdata/*-pd-p2p-plugins.yaml, byte copies of the experiment repo's
// epp-cm files) load through the real registry and loader and the runner's data-graph steps: every arm has the same
// llm-d multi-turn P2P wiring (precise prefix index, p2p-source-producer on the prefill profile), a prefill and a
// decode profile, and a P/D decider; the group arm's startup gate accepts its wiring.
func TestPDP2PRunConfigsLoad(t *testing.T) {
	for _, arm := range []struct {
		file    string
		group   bool
		decider string
	}{
		{"testdata/group-pd-p2p-plugins.yaml", true, "split"},
		{"testdata/tp-pd-p2p-plugins.yaml", false, disagg.PrefixBasedPDDeciderPluginType},
		{"testdata/fcfs-pd-p2p-plugins.yaml", false, disagg.PrefixBasedPDDeciderPluginType},
	} {
		t.Run(arm.file, func(t *testing.T) {
			cfg, err := os.ReadFile(arm.file)
			require.NoError(t, err)
			loader.RegisterFeatureGate(flowcontrol.FeatureGate, false)
			NewRunner().registerInTreePlugins()
			raw, _, err := loader.LoadRawConfig(cfg, logr.Discard())
			require.NoError(t, err)
			handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil },
				fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			loaded, err := loader.InstantiateAndConfigure(raw, handle, logr.Discard())
			require.NoError(t, err)
			require.NoError(t, datalayer.CreateMissingDataProducers(context.Background(), fwkplugin.DefaultProducerRegistry, fwkplugin.Registry, handle))
			phases := datalayer.ResolveDataProducerPhases(handle.GetAllPlugins(), loaded.DataProducerPhases)
			_, err = datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins(), datalayer.WithDataProducerPhases(phases))
			require.NoError(t, err, "every consumer's required data has a producer")

			// the runner's data-layer steps: every registrant declares its sources, then the runtime configures
			rt := datalayer.NewRuntime(time.Second)
			for _, p := range handle.GetAllPlugins() {
				if registrant, ok := p.(fwkdl.Registrant); ok {
					require.NoError(t, registrant.RegisterDependencies(rt), "%s RegisterDependencies", p.TypedName())
				}
			}
			require.NoError(t, rt.Configure(loaded.DataConfig, logr.Discard()), "the data layer configures")
			if err := fwkplugin.ValidatePluginStability(handle, false); err != nil {
				t.Logf("NEEDS --allow-experimental-plugins: %v", err)
			}

			require.NotNil(t, handle.Plugin("precise-prefix-cache-producer"), "the P2P index")
			require.NotNil(t, handle.Plugin("p2p-source-producer"), "the P2P source pick")
			h, ok := handle.Plugin("pd").(*disagg.Handler)
			require.True(t, ok, "the disagg profile handler")
			require.Equal(t, arm.decider, h.PrefillDeciderName())
			require.NotNil(t, loaded.DataConfig, "the explicit dataLayer section")

			profiles := map[string][]string{}
			for _, p := range raw.SchedulingProfiles {
				for _, ref := range p.Plugins {
					profiles[p.Name] = append(profiles[p.Name], ref.PluginRef)
				}
			}
			require.Contains(t, profiles["prefill"], "prefill-filter")
			require.Contains(t, profiles["decode"], "decode-filter")
			if arm.group {
				g, ok := handle.Plugin("group").(*groupsched.GroupScheduler)
				require.True(t, ok)
				require.NoError(t, g.RegisterDependencies(noopRegistrar{}), "the group's P/D startup gate")
				require.Contains(t, profiles["decode"], "group", "the group's Filter pins the decode profile")
			}
		})
	}
}
