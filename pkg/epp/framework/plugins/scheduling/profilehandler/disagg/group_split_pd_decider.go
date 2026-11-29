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

package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	// GroupSplitPDDeciderPluginType is the type-name of the groupSplitPDDecider plugin.
	GroupSplitPDDeciderPluginType = "group-split-pd-decider"
)

// splitVerdictReader is the group scheduler's read-only P/D verdict: whether a released request is its
// thread's cold seat ENTRY, marked at the seat to be prefilled on a prefill pod. known is false for a
// request the group does not track. Declared here, on the consumer's side, so this package does not
// import the policy.
type splitVerdictReader interface {
	plugin.Plugin
	SplitVerdict(requestID string) (split, known bool)
}

// GroupSplitPDDeciderConfig holds the configuration for the groupSplitPDDecider plugin.
type GroupSplitPDDeciderConfig struct {
	// GroupScheduler names the group-scheduler plugin whose seat-time verdict this decider reads. The
	// pluginRef tag makes the loader construct that plugin first.
	GroupScheduler string `json:"groupScheduler" pluginRef:""`
}

// compile-time type assertion
var _ deciderPlugin = &GroupSplitPDDecider{}

// GroupSplitPDDecider disaggregates exactly the requests the group scheduler marked at their seat: a
// thread's cold ENTRY (a first turn or a re-entry) whose local prefill on its seat engine exceeds that
// engine's prefill chunk. It decides nothing itself — the policy is the group's, taken where the seat is.
// Every other request (an unmarked one, an untracked one) is decoded with a local prefill.
type GroupSplitPDDecider struct {
	typedName plugin.TypedName
	groupName string
	reader    splitVerdictReader
}

// GroupSplitPDDeciderConfigParser parses the decider's parameters strictly; the loader also uses it to
// order the plugins (the decider depends on the group scheduler it names).
func GroupSplitPDDeciderConfigParser(rawParameters *json.Decoder, _ plugin.Handle) (any, error) {
	cfg := GroupSplitPDDeciderConfig{}
	if rawParameters != nil {
		rawParameters.DisallowUnknownFields()
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", GroupSplitPDDeciderPluginType, err)
		}
	}
	if cfg.GroupScheduler == "" {
		return nil, fmt.Errorf("%s needs groupScheduler: the name of the group-scheduler plugin whose verdict it reads", GroupSplitPDDeciderPluginType)
	}
	return cfg, nil
}

// GroupSplitPDDeciderPluginFactory defines the factory function for the GroupSplitPDDecider. It fails
// closed: a decider that cannot reach its group scheduler would keep every request local, silently.
func GroupSplitPDDeciderPluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	parsed, err := GroupSplitPDDeciderConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	cfg := parsed.(GroupSplitPDDeciderConfig)
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	raw := handle.Plugin(cfg.GroupScheduler)
	if raw == nil {
		return nil, fmt.Errorf("%s %q names groupScheduler %q, but this config has no plugin of that name", GroupSplitPDDeciderPluginType, name, cfg.GroupScheduler)
	}
	reader, ok := raw.(splitVerdictReader)
	if !ok {
		return nil, fmt.Errorf("%s %q names groupScheduler %q, which is a '%s' and gives no split verdict", GroupSplitPDDeciderPluginType, name, cfg.GroupScheduler, raw.TypedName().Type)
	}
	return &GroupSplitPDDecider{
		typedName: plugin.TypedName{Type: GroupSplitPDDeciderPluginType, Name: name},
		groupName: cfg.GroupScheduler,
		reader:    reader,
	}, nil
}

// TypedName returns the typed name of the plugin.
func (d *GroupSplitPDDecider) TypedName() plugin.TypedName {
	return d.typedName
}

// GroupSchedulerName is the group scheduler this decider reads (the group's startup gate checks it).
func (d *GroupSplitPDDecider) GroupSchedulerName() string {
	return d.groupName
}

func (d *GroupSplitPDDecider) disaggregate(_ context.Context, request *scheduling.InferenceRequest, _ scheduling.Endpoint) bool {
	if request == nil || d.reader == nil {
		return false
	}
	split, known := d.reader.SplitVerdict(request.RequestID)
	return known && split
}
