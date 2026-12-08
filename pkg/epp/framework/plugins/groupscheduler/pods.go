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
	"context"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// pod is a decode pod that threads can be seated on.
type pod struct {
	endpoint fwkdl.Endpoint
	threads  map[*thread]struct{}
}

// RegisterDependencies subscribes the plugin to endpoint add and delete events.
func (g *GroupScheduler) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      g.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  g,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract keeps the pod list in step with the pool: a decode pod is added when
// it appears, and dropped when it leaves or stops being a decode pod.
func (g *GroupScheduler) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	md := event.Endpoint.GetMetadata()
	g.mu.Lock()
	defer g.mu.Unlock()
	p, known := g.pods[md.ID]
	switch {
	case event.Type == fwkdl.EventDelete:
		// A delete for an endpoint object the list no longer holds belongs to a
		// pod that was replaced under the same name.
		if known && p.endpoint == event.Endpoint {
			g.removePod(md.ID, p)
		}
	case !decodeCapable(md):
		if known {
			g.removePod(md.ID, p)
		}
	case known:
		p.endpoint = event.Endpoint
	default:
		g.pods[md.ID] = &pod{endpoint: event.Endpoint, threads: map[*thread]struct{}{}}
	}
	return nil
}

// removePod drops the pod. Its threads lose their seats and are seated again
// on their next request.
func (g *GroupScheduler) removePod(id fwkdl.ID, p *pod) {
	for t := range p.threads {
		t.seat = nil
	}
	delete(g.pods, id)
}

// decodeCapable reports whether threads can be seated on the endpoint: it has
// a decode role, or no role label.
func decodeCapable(md *fwkdl.EndpointMetadata) bool {
	switch md.Labels[bylabel.RoleLabel] {
	case "", bylabel.RoleDecode, bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return true
	default:
		return false
	}
}

// spaces returns the pod's GPU and CPU tier KV spaces in tokens. A configured
// value wins. Otherwise the GPU space is the pod's cache block size times its
// GPU blocks, zero until the pod reports them, and the CPU tier space is the
// tier size the pod reports, or the GPU space while it reports none.
func (g *GroupScheduler) spaces(p *pod) (gpuTokens, cpuTierTokens int) {
	m := p.endpoint.GetMetrics()
	gpuTokens = g.cfg.GPUSpaceTokens
	if gpuTokens == 0 && m != nil {
		gpuTokens = m.CacheBlockSize * m.CacheNumBlocks
	}
	cpuTierTokens = g.cfg.CPUTierSpaceTokens
	if cpuTierTokens == 0 && m != nil {
		cpuTierTokens = m.KvCacheMaxTokenCapacity
	}
	if cpuTierTokens == 0 {
		cpuTierTokens = gpuTokens
	}
	return gpuTokens, cpuTierTokens
}
