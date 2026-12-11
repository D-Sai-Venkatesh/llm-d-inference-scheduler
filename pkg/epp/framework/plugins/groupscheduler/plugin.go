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

// Package groupscheduler admits agent sessions and seats each of their
// threads on one pod, so that a seated thread's KV cache is not pushed out by
// other sessions. Each pod admits sessions only while they fit its KV budget.
package groupscheduler

import (
	"encoding/json"
	"fmt"
	"sync"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// PluginType is the plugin type registered with the framework.
const PluginType = "group-scheduler"

var (
	_ fwkdl.Registrant               = &GroupScheduler{}
	_ fwkdl.EndpointExtractor        = &GroupScheduler{}
	_ fwkplugin.ConsumerPlugin       = &GroupScheduler{}
	_ fwkplugin.ProducerPlugin       = &GroupScheduler{}
	_ fwkrh.RequestHeaderProcessor   = &GroupScheduler{}
	_ flowcontrol.FairnessPolicy     = &GroupScheduler{}
	_ flowcontrol.OrderingPolicy     = &GroupScheduler{}
	_ flowcontrol.SaturationDetector = &GroupScheduler{}
	_ fwksched.Filter                = &GroupScheduler{}
	_ fwkrh.PreRequest               = &GroupScheduler{}
	_ fwkrh.ResponseBodyProcessor    = &GroupScheduler{}
	_ fwkrh.RequestAbandoned         = &GroupScheduler{}
)

type GroupScheduler struct {
	typedName fwkplugin.TypedName
	cfg       config

	mu       sync.Mutex
	pods     map[fwkdl.ID]*pod
	sessions map[string]*session
	// runningRequests is keyed by request id.
	runningRequests map[string]*runningRequest
	// heldTurns is keyed by turn key.
	heldTurns map[string]*heldTurn
	// notSentRequests holds the ids of the running requests that have not
	// reached PreRequest yet.
	notSentRequests map[string]struct{}
	// abandonedRequests holds the ids of the tracked requests that were
	// abandoned, with when: flow control can leave a cancelled request at its
	// queue head for a while, and Pick must not dispatch it.
	abandonedRequests map[string]time.Time
	numDispatches     uint64
	numSeatings       uint64
	lastCleanupAt     time.Time
	// now is the clock, settable in tests.
	now     func() time.Time
	metrics *metrics

	warnRequestWithoutTokens   sync.Once
	warnPrefillWithoutHeldTurn sync.Once
	warnDispatchedWithoutPick  sync.Once
}

// Factory builds a GroupScheduler from its parameters, and registers its
// metrics with the handle's registry.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := defaultConfig()
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin: %w", PluginType, err)
		}
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' plugin: %w", PluginType, err)
	}
	g := &GroupScheduler{
		typedName:         fwkplugin.TypedName{Type: PluginType, Name: name},
		cfg:               cfg,
		pods:              map[fwkdl.ID]*pod{},
		sessions:          map[string]*session{},
		runningRequests:   map[string]*runningRequest{},
		heldTurns:         map[string]*heldTurn{},
		notSentRequests:   map[string]struct{}{},
		abandonedRequests: map[string]time.Time{},
		now:               time.Now,
	}
	instance := name
	if instance == "" {
		instance = PluginType
	}
	g.metrics = newMetrics(g, instance)
	if handle != nil {
		if reg := handle.Metrics(); reg != nil {
			for _, c := range g.metrics.collectors() {
				if err := reg.Register(c); err != nil {
					return nil, fmt.Errorf("registering the metrics of the '%s' plugin: %w", PluginType, err)
				}
			}
		}
	}
	return g, nil
}

func (g *GroupScheduler) TypedName() fwkplugin.TypedName {
	return g.typedName
}
