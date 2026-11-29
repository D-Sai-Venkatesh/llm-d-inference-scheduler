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
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// verdictStub is a group scheduler as the decider sees it: a fixed verdict per request id.
type verdictStub struct {
	verdicts map[string]bool // id -> split; absent = untracked
}

func (v *verdictStub) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "group-scheduler", Name: "group"}
}

func (v *verdictStub) SplitVerdict(id string) (bool, bool) {
	split, known := v.verdicts[id]
	return split, known
}

// notAReader is a plugin that gives no verdict.
type notAReader struct{}

func (notAReader) TypedName() plugin.TypedName { return plugin.TypedName{Type: "other", Name: "group"} }

func decoder(s string) *json.Decoder { return json.NewDecoder(strings.NewReader(s)) }

func TestGroupSplitDeciderConfig(t *testing.T) {
	_, err := GroupSplitPDDeciderConfigParser(decoder(`{}`), nil)
	require.ErrorContains(t, err, "groupScheduler", "a decider that names no group would keep everything local")
	_, err = GroupSplitPDDeciderConfigParser(decoder(`{"groupScheduler":"g","threshold":1}`), nil)
	require.Error(t, err, "unknown fields are refused")
	parsed, err := GroupSplitPDDeciderConfigParser(decoder(`{"groupScheduler":"g"}`), nil)
	require.NoError(t, err)
	require.Equal(t, "g", parsed.(GroupSplitPDDeciderConfig).GroupScheduler)
	// the loader orders plugins by this tag: the group scheduler is constructed first
	field, ok := reflect.TypeOf(GroupSplitPDDeciderConfig{}).FieldByName("GroupScheduler")
	require.True(t, ok)
	_, tagged := field.Tag.Lookup("pluginRef")
	require.True(t, tagged)
}

func TestGroupSplitDeciderFactoryFailsClosed(t *testing.T) {
	_, err := GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), nil)
	require.Error(t, err, "no handle")

	h := testutils.NewTestHandle(t.Context())
	_, err = GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), h)
	require.ErrorContains(t, err, "no plugin of that name")

	h.AddPlugin("group", notAReader{})
	_, err = GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), h)
	require.ErrorContains(t, err, "gives no split verdict")
}

func TestGroupSplitDeciderReadsTheGroupVerdict(t *testing.T) {
	h := testutils.NewTestHandle(t.Context())
	h.AddPlugin("group", &verdictStub{verdicts: map[string]bool{"entry": true, "turn": false}})
	built, err := GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), h)
	require.NoError(t, err)
	d := built.(*GroupSplitPDDecider)
	require.Equal(t, plugin.TypedName{Type: GroupSplitPDDeciderPluginType, Name: "split"}, d.TypedName())
	require.Equal(t, "group", d.GroupSchedulerName())

	ctx := context.Background()
	for id, want := range map[string]bool{"entry": true, "turn": false, "untracked": false} {
		require.Equal(t, want, d.disaggregate(ctx, &scheduling.InferenceRequest{RequestID: id}, nil), id)
	}
	require.False(t, d.disaggregate(ctx, nil, nil), "no request, no split")
}

// The handler runs the prefill profile exactly for the requests the group marked.
func TestGroupSplitDeciderDrivesTheHandler(t *testing.T) {
	h := testutils.NewTestHandle(t.Context())
	h.AddPlugin("group", &verdictStub{verdicts: map[string]bool{"entry": true, "turn": false}})
	built, err := GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), h)
	require.NoError(t, err)
	handler := NewDisaggProfileHandler("decode", "prefill", "encode", built.(deciderPlugin), nil)

	profiles := map[string]scheduling.SchedulerProfile{"decode": nil, "prefill": nil}
	decodeEP := scheduling.NewEndpoint(nil, nil, nil)
	run := func(id string) map[string]scheduling.SchedulerProfile {
		results := map[string]*scheduling.ProfileRunResult{
			"decode": {TargetEndpoints: []scheduling.Endpoint{decodeEP}},
		}
		return handler.Pick(context.Background(), &scheduling.InferenceRequest{RequestID: id}, profiles, results)
	}
	_, prefill := run("entry")["prefill"]
	require.True(t, prefill, "a marked entry runs the prefill profile")
	require.Empty(t, run("turn"), "an unmarked turn completes without a prefill pod")
	require.Empty(t, run("untracked"), "an untracked request stays local")
}

// The handler names its prefill decider (the group scheduler's startup gate checks it is the group's).
func TestHandlerNamesItsPrefillDecider(t *testing.T) {
	h := testutils.NewTestHandle(t.Context())
	h.AddPlugin("group", &verdictStub{})
	built, err := GroupSplitPDDeciderPluginFactory("split", decoder(`{"groupScheduler":"group"}`), h)
	require.NoError(t, err)
	require.Equal(t, "split", NewDisaggProfileHandler("decode", "prefill", "encode", built.(deciderPlugin), nil).PrefillDeciderName())
	require.Empty(t, NewDisaggProfileHandler("decode", "prefill", "encode", nil, nil).PrefillDeciderName())
}
