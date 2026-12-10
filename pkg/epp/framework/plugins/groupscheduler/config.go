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
	"errors"
	"fmt"
)

const (
	defaultGPUSpaceFraction              = 0.80
	defaultCPUTierSpaceFraction          = 0.95
	defaultBlockSizeTokens               = 64
	defaultMaxInFlightRequestsPerSession = 64
	defaultQuantum                       = 8
	defaultIdleSeconds                   = 20
	defaultForgetAfterSeconds            = 3600
	defaultRunningRequestTimeoutSeconds  = 9300
	defaultCleanupIntervalSeconds        = 60

	servingOrderLeastRecentlyServed = "leastRecentlyServed"
	servingOrderFCFS                = "fcfs"
)

// config holds the plugin parameters. A space left at zero is taken from what
// the pod reports.
type config struct {
	// GPUSpaceTokens is a pod's GPU KV space in tokens. When zero it is the
	// pod's cache block size times its number of GPU blocks.
	GPUSpaceTokens int `json:"gpuSpaceTokens,omitempty"`
	// CPUTierSpaceTokens is a pod's CPU tier KV space in tokens. When zero it is
	// the tier size the pod reports, or the GPU space while it reports none.
	CPUTierSpaceTokens int `json:"cpuTierSpaceTokens,omitempty"`
	// GPUSpaceFraction and CPUTierSpaceFraction are the shares of each space
	// the scheduler fills, in (0, 1]. They default to 0.80 and 0.95.
	GPUSpaceFraction     float64 `json:"gpuSpaceFraction,omitempty"`
	CPUTierSpaceFraction float64 `json:"cpuTierSpaceFraction,omitempty"`
	// MaxNumSeqs is the model server's limit on running requests. When zero
	// only the KV spaces limit dispatch.
	MaxNumSeqs int `json:"maxNumSeqs,omitempty"`
	// BlockSizeTokens is the number of tokens per block in the scheduler's
	// index. It need not match the model server's block size.
	BlockSizeTokens int `json:"blockSizeTokens,omitempty"`
	// MaxInFlightRequestsPerSession bounds how many requests of one session
	// may run at once. It defaults to 64.
	MaxInFlightRequestsPerSession int `json:"maxInFlightRequestsPerSession,omitempty"`
	// ServingOrder orders the requests waiting on one pod:
	// "leastRecentlyServed", the default, serves the session served longest ago
	// first; "fcfs" serves the request that arrived first.
	ServingOrder string `json:"servingOrder,omitempty"`
	// Quantum is how many of a session's requests complete, counted from when
	// it is seated, before it may be asked to give its seats to a waiting
	// session. It defaults to 8.
	Quantum int `json:"quantum,omitempty"`
	// IdleSeconds is how long a seated thread with nothing waiting or running
	// keeps its seat before the seat may be given to another, and how long a
	// turn whose probe the P/D decider refused holds its GPU space with no call
	// in flight. It defaults to 20.
	IdleSeconds float64 `json:"idleSeconds,omitempty"`
	// ForgetAfterSeconds is how long a session or thread with no seat, nothing
	// waiting and nothing running is remembered after its last activity. It
	// defaults to 3600.
	ForgetAfterSeconds float64 `json:"forgetAfterSeconds,omitempty"`
	// RunningRequestTimeoutSeconds is how long a request may count as running:
	// one still running then is taken as lost, its end unseen, and stops
	// counting. It defaults to 9300.
	RunningRequestTimeoutSeconds float64 `json:"runningRequestTimeoutSeconds,omitempty"`
	// CleanupIntervalSeconds is how often the scheduler looks for lost requests
	// and for sessions and threads to forget. It defaults to 60.
	CleanupIntervalSeconds float64 `json:"cleanupIntervalSeconds,omitempty"`
}

func defaultConfig() config {
	return config{
		GPUSpaceFraction:     defaultGPUSpaceFraction,
		CPUTierSpaceFraction: defaultCPUTierSpaceFraction,
		BlockSizeTokens:      defaultBlockSizeTokens,

		MaxInFlightRequestsPerSession: defaultMaxInFlightRequestsPerSession,
		ServingOrder:                  servingOrderLeastRecentlyServed,
		Quantum:                       defaultQuantum,
		IdleSeconds:                   defaultIdleSeconds,
		ForgetAfterSeconds:            defaultForgetAfterSeconds,
		RunningRequestTimeoutSeconds:  defaultRunningRequestTimeoutSeconds,
		CleanupIntervalSeconds:        defaultCleanupIntervalSeconds,
	}
}

func (c config) validate() error {
	if c.GPUSpaceTokens < 0 || c.CPUTierSpaceTokens < 0 || c.MaxNumSeqs < 0 {
		return errors.New("gpuSpaceTokens, cpuTierSpaceTokens and maxNumSeqs must not be negative")
	}
	if c.GPUSpaceFraction <= 0 || c.GPUSpaceFraction > 1 {
		return fmt.Errorf("gpuSpaceFraction must be in (0, 1], got %v", c.GPUSpaceFraction)
	}
	if c.CPUTierSpaceFraction <= 0 || c.CPUTierSpaceFraction > 1 {
		return fmt.Errorf("cpuTierSpaceFraction must be in (0, 1], got %v", c.CPUTierSpaceFraction)
	}
	if c.BlockSizeTokens <= 0 {
		return fmt.Errorf("blockSizeTokens must be positive, got %d", c.BlockSizeTokens)
	}
	if c.MaxInFlightRequestsPerSession <= 0 {
		return fmt.Errorf("maxInFlightRequestsPerSession must be positive, got %d", c.MaxInFlightRequestsPerSession)
	}
	if c.Quantum <= 0 || c.IdleSeconds <= 0 {
		return fmt.Errorf("quantum and idleSeconds must be positive, got %d and %v", c.Quantum, c.IdleSeconds)
	}
	if c.ForgetAfterSeconds <= 0 || c.RunningRequestTimeoutSeconds <= 0 || c.CleanupIntervalSeconds <= 0 {
		return errors.New("forgetAfterSeconds, runningRequestTimeoutSeconds and cleanupIntervalSeconds must be positive")
	}
	if _, ok := servingOrders[c.ServingOrder]; !ok {
		return fmt.Errorf("servingOrder must be %q or %q, got %q",
			servingOrderLeastRecentlyServed, servingOrderFCFS, c.ServingOrder)
	}
	return nil
}
