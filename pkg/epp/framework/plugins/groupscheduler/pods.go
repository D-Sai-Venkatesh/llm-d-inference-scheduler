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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// pod is a decode pod that threads can be seated on.
type pod struct {
	endpoint      fwkdl.Endpoint
	seatedThreads map[*thread]struct{}
	// cache is the pod's index: an LRU of the hashes of the blocks the pod is
	// expected to have cached, in blocks of blockSizeTokens tokens. It changes
	// only when a request is sent to the pod, and by LRU eviction.
	// cacheGeneration counts its changes, for protect, the pod's last serving
	// choice.
	cache           *approximateprefix.HashLRU
	cacheGeneration uint64
	protect         *protectMemo
	// seatedSpace is the CPU tier space promised to the seated threads: room
	// for each one's last prompt.
	seatedSpace blockSpace
	// runningSpace is the GPU space of the requests running on the pod, and
	// numRunningRequests their count.
	runningSpace       blockSpace
	numRunningRequests int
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
	case !isDecodePod(md):
		if known {
			g.removePod(md.ID, p)
		}
	case known:
		p.endpoint = event.Endpoint
	default:
		g.pods[md.ID] = &pod{
			endpoint:      event.Endpoint,
			seatedThreads: map[*thread]struct{}{},
			cache:         approximateprefix.NewHashLRU(0),
			seatedSpace:   newBlockSpace(),
			runningSpace:  newBlockSpace(),
		}
	}
	return nil
}

// removePod drops the pod with its cache and spaces. Its threads lose their
// seats: a session left with no seat joins the admission queue, and a thread of
// a session seated elsewhere is seated again on its next request.
func (g *GroupScheduler) removePod(id fwkdl.ID, p *pod) {
	now := g.now()
	for t := range p.seatedThreads {
		g.releaseSeat(t, now)
	}
	for t, claimed := range g.claims {
		if claimed == p {
			delete(g.claims, t)
		}
	}
	delete(g.pods, id)
}

// isDecodePod reports whether threads can be seated on the endpoint: it has a
// decode role, or no role label.
func isDecodePod(md *fwkdl.EndpointMetadata) bool {
	switch md.Labels[bylabel.RoleLabel] {
	case "", bylabel.RoleDecode, bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return true
	default:
		return false
	}
}

// kvSpaceTokens returns the pod's GPU and CPU tier KV spaces in tokens. A
// configured value wins. Otherwise the GPU space is the pod's cache block size
// times its GPU blocks, zero until the pod reports them, and the CPU tier space
// is the tier size the pod reports, or the GPU space while it reports none.
func (g *GroupScheduler) kvSpaceTokens(p *pod) (gpuTokens, cpuTierTokens int) {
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

// resizeCacheToCPUTier keeps the cache's capacity equal to the pod's CPU tier
// space in blocks, so that the cache evicts when the pod would. The space is
// often unknown when the pod is added and can grow when the pod first reports
// its tier, so callers run this before each use of the cache.
func (g *GroupScheduler) resizeCacheToCPUTier(p *pod) {
	_, cpuTierTokens := g.kvSpaceTokens(p)
	if n := cpuTierTokens / g.cfg.BlockSizeTokens; p.cache.Cap() != n {
		p.cache.Resize(n)
		p.cacheGeneration++
	}
}

// addToCache adds a request's prompts to the pod's cache, which now holds them.
// The caller holds g.mu.
func (g *GroupScheduler) addToCache(p *pod, prompts [][]prefixhash.BlockHash) {
	g.resizeCacheToCPUTier(p)
	addPromptsToCache(p.cache, prompts)
	p.cacheGeneration++
}

// maxBlocksForSeatedThreads is the share of the pod's CPU tier space, in
// blocks, that seated threads may take.
func (g *GroupScheduler) maxBlocksForSeatedThreads(p *pod) int {
	_, cpuTierTokens := g.kvSpaceTokens(p)
	return int(g.cfg.CPUTierSpaceFraction*float64(cpuTierTokens)) / g.cfg.BlockSizeTokens
}

// maxBlocksForRunningRequests is the share of the pod's GPU space, in blocks,
// that the requests running on it may take.
func (g *GroupScheduler) maxBlocksForRunningRequests(p *pod) int {
	gpuTokens, _ := g.kvSpaceTokens(p)
	return int(g.cfg.GPUSpaceFraction*float64(gpuTokens)) / g.cfg.BlockSizeTokens
}
