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
	defaultGPUSpaceFraction     = 0.80
	defaultCPUTierSpaceFraction = 0.95
	defaultBlockSizeTokens      = 64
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
}

func defaultConfig() config {
	return config{
		GPUSpaceFraction:     defaultGPUSpaceFraction,
		CPUTierSpaceFraction: defaultCPUTierSpaceFraction,
		BlockSizeTokens:      defaultBlockSizeTokens,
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
	return nil
}
