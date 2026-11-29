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

// THE POD SIDE: the detector's answer (and the capacity it learns), the endpoint life cycle, and
// the startup gate that refuses to run without the plugins this one reads.

import (
	"context"
	"fmt"
	"sort"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// Saturation answers the flow controller's pool gate: 0.0 (NOT saturated), always. It is also
// where capacity is learned, from the candidates it is handed — this runs about once a millisecond,
// so the path is built to touch neither the scheduler's mutex nor the logger once an engine is
// known (see learnFromCandidates).
func (r *GroupScheduler) Saturation(_ context.Context, candidates []fwkdl.Endpoint) float64 {
	r.learnFromCandidates(candidates)
	return 0
}

// learnFromCandidates takes capacity from the LIVE candidate set on Saturation's own path, which is
// the only place it now happens. It is written to stay off the scheduler's mutex: the learned and
// rejected sets decide first (capMu only), the metrics are read before any lock is taken, and a
// candidate with no geometry yet costs nothing.
func (r *GroupScheduler) learnFromCandidates(cands []fwkdl.Endpoint) {
	for _, e := range cands {
		if e == nil {
			continue
		}
		key := endpointKey(e.GetMetadata())
		if key == "" {
			continue
		}
		if r.cfg.disaggregated() && !servesDecode(e.GetMetadata()) {
			r.checkPrefillBlockSize(key, e.GetMetrics())
			continue // never an engine: nothing to learn
		}
		r.capMu.Lock()
		// KNOWN-SET GATE, PART ONE. The candidate slice is a SNAPSHOT: it can be older than a
		// delete that has already been processed, so a key in `cands` is not proof that the
		// endpoint is still ours. Learning for a key this plugin does not know creates a group for
		// an engine that has no delete left to come — a phantom group that takes seats forever.
		_, known := r.endpoints[key]
		_, done := r.learned[key]
		_, bad := r.rejected[key]
		at := r.epoch[key] // the key's generation BEFORE the learn: see below
		r.capMu.Unlock()
		if !known || done || bad {
			continue // nothing to do, and no lock taken
		}
		m := e.GetMetrics()
		if m == nil || m.CacheBlockSize <= 0 || m.CacheNumBlocks <= 0 {
			continue // the geometry has not arrived: don't wake the scheduler for it
		}
		// The one scheduler lock on this path, per engine, ONCE. capMu is NOT held across it, and the
		// scheduler is asked what it now holds BEFORE capMu is taken again.
		r.learnHookFn(key, learnStart)
		err := r.learnCapacity(key, m)
		learned := err == nil && r.sched.HasCapacityFor(key)
		r.learnHookFn(key, learnLearned)
		r.capMu.Lock()
		// DID THE ENDPOINT DIE WHILE WE WERE LEARNING IT? Two independent ways to tell, and BOTH
		// are needed. The epoch moves on a delete, which catches a delete that lands inside this
		// learn. The known-set catches the other order: the delete was processed BEFORE this learn
		// started (the epoch had already moved when it was read, so it cannot move again), and the
		// candidate slice that is driving this learn predates it. Either way the group this learn
		// just created belongs to an endpoint that is gone: it must not be marked (the re-added
		// endpoint has to learn again) and it must be TORN DOWN here, because the delete's own
		// teardown ran before the group existed — nothing else would.
		_, stillKnown := r.endpoints[key]
		stale := !stillKnown || r.epoch[key] != at
		switch {
		case stale:
			// no mark of either kind: the key returns to "never looked at"
		case err != nil:
			r.rejected[key] = struct{}{}
		case learned:
			r.learned[key] = struct{}{}
		}
		r.capMu.Unlock()
		if stale {
			// capMu is NOT held here: RemoveEngine takes the scheduler's own lock
			r.sched.RemoveEngine(key, r.now())
			r.logger.V(logutil.DEBUG).Info("group-scheduler: capacity learn discarded — the endpoint was deleted while it was being learned",
				"engine", key)
			continue
		}
		if err != nil {
			r.logger.V(logutil.DEFAULT).Info("group-scheduler: CAPACITY REJECTED from the live detector",
				"engine", r.sched.GroupLabel(key), "err", err.Error())
		}
	}
}

// learnPhase names the point in a capacity learn where the test-only seam is called: the two
// places a delete can interleave with it.
type learnPhase int

const (
	learnStart   learnPhase = iota // after the candidate snapshot's known-set read, before the learn
	learnLearned                   // after the learn, immediately before the mark
)

// learnHookFn calls the test-only seam if one is installed.
func (r *GroupScheduler) learnHookFn(key string, phase learnPhase) {
	if r.learnHook != nil {
		r.learnHook(key, phase)
	}
}

// learnCapacity takes ONE engine's measured capacity from a metrics snapshot, once per engine.
func (r *GroupScheduler) learnCapacity(engine string, m *fwkdl.Metrics) error {
	if m == nil || m.CacheBlockSize <= 0 || m.CacheNumBlocks <= 0 {
		return nil
	}
	if r.sched.HasCapacityFor(engine) {
		return nil
	}
	if err := r.sched.SetNumBlocksFor(engine, m.CacheBlockSize, m.CacheNumBlocks); err != nil {
		r.logBlockSizeMismatches()
		return err
	}
	seat, run := r.sched.BudgetsOf(engine)
	r.logger.V(logutil.DEFAULT).Info("group-scheduler: capacity learned",
		"engine", r.sched.GroupLabel(engine),
		"cacheBlockSize", m.CacheBlockSize, "numGpuBlocks", m.CacheNumBlocks,
		"budgetBlocks", seat, "runBudgetBlocks", run, "tierCapacityTokens", r.cfg.TierCapacityTokens)
	return nil
}

// checkBlockSize is the loud mismatch failure, and nothing else: a request that lands on an
// engine whose measured block size disagrees with the configured one FAILS here rather than being
// costed in the wrong unit. It learns no capacity and returns nil unless the two disagree.
func (r *GroupScheduler) checkBlockSize(engine string, m *fwkdl.Metrics) error {
	if m == nil || m.CacheBlockSize <= 0 || m.CacheNumBlocks <= 0 {
		return nil
	}
	// An agreeing engine needs nothing from this call, and asking the scheduler about it would
	// create its group with no capacity — a state that should not exist.
	if m.CacheBlockSize == r.cfg.BlockSizeTokens {
		return nil
	}
	if r.sched.HasCapacityFor(engine) {
		return nil
	}
	if err := r.sched.SetNumBlocksFor(engine, m.CacheBlockSize, 0); err != nil {
		r.logBlockSizeMismatches()
		return err
	}
	return nil
}

// logBlockSizeMismatches names EVERY mismatched engine, not just the one that failed first: a
// single engine's misconfigured block size must not hide behind another's.
func (r *GroupScheduler) logBlockSizeMismatches() {
	for bad, berr := range r.sched.BlockSizeMismatches() {
		r.logger.V(logutil.DEFAULT).Info("group-scheduler: BLOCK SIZE MISMATCH — this engine's measured block size disagrees with the configured one, so its budget would be in the wrong unit; fix --block-size or blockSizeTokens",
			"engine", bad, "err", berr.Error())
	}
}

// Extract follows the endpoint lifecycle: an added or updated endpoint is REMEMBERED (the gauge
// reports it while its capacity is unknown) and a deleted one tears its group down. Capacity is
// not learned here — the event carries no metrics — but the block-size mismatch is still loud.
func (r *GroupScheduler) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil {
		return nil
	}
	switch event.Type {
	case fwkdl.EventDelete:
		r.notePrefill(event.Endpoint.GetMetadata(), false)
		r.forgetEndpoint(event.Endpoint.GetMetadata())
		return nil
	case fwkdl.EventAddOrUpdate:
		md := event.Endpoint.GetMetadata()
		if r.cfg.disaggregated() {
			r.notePrefill(md, servesPrefillOnly(md))
			if md != nil && !servesDecode(md) {
				// a RELABEL from decode to prefill arrives as an update: the endpoint stops being an engine
				// (its group is torn down, its threads exit) instead of keeping seats it will never serve
				if r.isKnown(md) {
					r.forgetEndpoint(md)
				}
				return nil
			}
		}
		// No capacity learning here: the creation event carries no metrics yet (it fires before the
		// first scrape); capacity is learned from the live candidates.
		r.rememberEndpoint(md)
		return nil
	}
	return nil
}

// RegisterDependencies runs after every plugin is constructed: the STARTUP fail-closed gate lives
// here, because a plugin cannot see its siblings at Factory time. No thread identity — or one
// whose block length disagrees with ours — and the process refuses to start rather than running a
// degraded queue key or charging every request the wrong cost.
func (r *GroupScheduler) RegisterDependencies(reg fwkdl.Registrar) error {
	if err := r.validateThreadProducer(); err != nil {
		return err
	}
	if err := r.validateResidencyProducer(); err != nil {
		return err
	}
	if err := r.validateDisaggregation(); err != nil {
		return err
	}
	return reg.Register(fwkdl.PendingRegistration{
		Owner:      r.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  r,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// rememberEndpoint adds an endpoint to the KNOWN set, which is what capacity_missing reports on.
func (r *GroupScheduler) rememberEndpoint(md *fwkdl.EndpointMetadata) {
	if md == nil {
		return
	}
	// THE ONE ROLE GATE (disaggregation): an endpoint that is never KNOWN is never learned, so it never
	// becomes an engine — no seat budget, no seated thread. Prefill pods are the decider's, not ours.
	if r.cfg.disaggregated() && !servesDecode(md) {
		return
	}
	key := endpointKey(md)
	r.capMu.Lock()
	defer r.capMu.Unlock()
	if _, ok := r.endpoints[key]; !ok {
		// the HANDLE is not stored on purpose: a remembered endpoint's metrics are a construction-time
		// clone, so the live candidate set is the only input that sees the geometry arrive
		r.endpoints[key] = struct{}{}
	}
}

// forgetEndpoint drops an endpoint from the KNOWN set and tears its group down.
func (r *GroupScheduler) forgetEndpoint(md *fwkdl.EndpointMetadata) {
	if md == nil {
		return
	}
	key := endpointKey(md)
	r.capMu.Lock()
	delete(r.endpoints, key)
	// THE MARKS ARE PART OF THE DELETION. A pod is deleted on every not-ready state and the same
	// name comes back on the next ready one, so a surviving "learned" would describe a group that no
	// longer exists: the re-added endpoint would never be learned again and would run with no seats
	// (FCFS at N=1) for the rest of the run. Clearing them, and bumping the epoch, is what makes a
	// flap a re-learn rather than a permanent hole.
	delete(r.learned, key)
	delete(r.rejected, key)
	r.epoch[key]++
	r.capMu.Unlock()
	// tear the engine's group down: its threads are exited, their seats and bindings dropped, its
	// budget/index gone (leaving charges on a dead engine poisons every later budget decision on a
	// scale-down).
	r.sched.RemoveEngine(key, r.now())
}

// knownEndpoints is the sorted KNOWN endpoint set (the capacity_missing gauge reports it).
func (r *GroupScheduler) knownEndpoints() []string {
	r.capMu.Lock()
	keys := make([]string, 0, len(r.endpoints))
	for key := range r.endpoints {
		keys = append(keys, key)
	}
	r.capMu.Unlock()
	sort.Strings(keys)
	return keys
}

// isKnown reports whether the endpoint is in the KNOWN set.
func (r *GroupScheduler) isKnown(md *fwkdl.EndpointMetadata) bool {
	r.capMu.Lock()
	defer r.capMu.Unlock()
	_, ok := r.endpoints[endpointKey(md)]
	return ok
}

// notePrefill keeps the set of dedicated prefill endpoints (disaggregation) and hands its size to the
// scheduler: a split needs one. Off, it does nothing.
func (r *GroupScheduler) notePrefill(md *fwkdl.EndpointMetadata, prefill bool) {
	if !r.cfg.disaggregated() || md == nil {
		return
	}
	key := endpointKey(md)
	r.capMu.Lock()
	if prefill {
		r.prefillEps[key] = struct{}{}
	} else {
		delete(r.prefillEps, key)
		delete(r.prefillChecked, key)
	}
	n := len(r.prefillEps)
	r.capMu.Unlock()
	r.sched.SetPrefillPods(n) // capMu is not held: the scheduler takes its own lock
}

// servesPrefillOnly is a DEDICATED prefill endpoint: the prefill-filter takes it and the decode-filter
// does not (role prefill or encode-prefill). Only these make a split safe: a mixed pod is an engine.
func servesPrefillOnly(md *fwkdl.EndpointMetadata) bool {
	if md == nil {
		return false
	}
	role := md.Labels[bylabel.RoleLabel]
	return role == bylabel.RolePrefill || role == bylabel.RoleEncodePrefill
}

// checkPrefillBlockSize (disaggregation) checks ONCE per prefill endpoint that its measured block size is
// this policy's: the KV it computes is pulled into the decode engines' blocks. A mismatch is logged
// loudly; the endpoint is not ours to refuse (the prefill profile picks it).
func (r *GroupScheduler) checkPrefillBlockSize(key string, m *fwkdl.Metrics) {
	if m == nil || m.CacheBlockSize <= 0 {
		return // the geometry has not arrived: check on a later scrape
	}
	r.capMu.Lock()
	_, isPrefill := r.prefillEps[key]
	_, done := r.prefillChecked[key]
	mismatch := isPrefill && !done && m.CacheBlockSize != r.cfg.BlockSizeTokens
	if isPrefill && !done {
		r.prefillChecked[key] = struct{}{} // checked and marked in ONE section: concurrent scrapes count it once
		if mismatch {
			r.prefillMismatch++
		}
	}
	r.capMu.Unlock()
	if mismatch {
		r.logger.V(logutil.DEFAULT).Info("group-scheduler: PREFILL BLOCK SIZE MISMATCH — a prefill endpoint's KV block size differs from this policy's; its transfers to the decode engines will not line up",
			"endpoint", key, "prefillBlockSize", m.CacheBlockSize, "blockSizeTokens", r.cfg.BlockSizeTokens)
	}
}

// servesDecode is the decode-filter's own set (bylabel.NewDecodeRole): no role label, or decode,
// prefill-decode, encode-prefill-decode. The engines the group seats on must be exactly the decode
// profile's candidates.
func servesDecode(md *fwkdl.EndpointMetadata) bool {
	role, defined := md.Labels[bylabel.RoleLabel]
	if !defined {
		return true
	}
	switch role {
	case bylabel.RoleDecode, bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return true
	}
	return false
}

// endpointKey is the engine id every capacity path speaks: the endpoint's namespaced name.
func endpointKey(md *fwkdl.EndpointMetadata) string {
	if md == nil {
		return ""
	}
	if md.ID.Name != "" {
		return md.ID.String()
	}
	return fmt.Sprint(md)
}
