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
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// queueHead is the head request of one flow-control queue, which holds the
// requests of one session in arrival order.
type queueHead struct {
	queue    flowcontrol.FlowQueueAccessor
	enqueued time.Time
	// tracked is false for a request that carries no prompt token ids; the
	// group neither admits nor counts it.
	tracked bool
	blocks  promptBlocks
	session *session
	thread  *thread
}

// NewState returns no per-band state: the group keeps its state in the plugin.
func (g *GroupScheduler) NewState(context.Context) any { return nil }

// Pick chooses the queue whose head request is dispatched next. The head of an
// admitted session, or a request the group does not track, goes first, oldest
// first. Otherwise the waiting session that joined the admission queue first,
// when its oldest waiting request arrived, is seated where it fits best and
// its head goes. When it fits nowhere, nothing goes, and no session behind it
// is tried.
func (g *GroupScheduler) Pick(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
	if band == nil {
		return nil, nil //nolint:nilnil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	var ready, waiting *queueHead
	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		head := g.queueHeadOf(queue)
		switch {
		case head == nil:
		case !head.tracked || head.session.isAdmitted():
			if ready == nil || head.enqueued.Before(ready.enqueued) {
				ready = head
			}
		case waiting == nil || head.enqueued.Before(waiting.enqueued):
			waiting = head
		}
		return true
	})
	switch {
	case ready != nil:
		if ready.tracked {
			if ready.thread.seat == nil {
				// A new or unseated thread of an admitted session is seated even
				// over budget: seated sessions come before waiting ones.
				g.seatOnBestPod(ready.thread, ready.blocks, true)
			}
			g.chargeSeat(ready.thread, ready.blocks)
		}
		return ready.queue, nil
	case waiting != nil && g.seatOnBestPod(waiting.thread, waiting.blocks, false):
		g.chargeSeat(waiting.thread, waiting.blocks)
		return waiting.queue, nil
	}
	return nil, nil //nolint:nilnil
}

// queueHeadOf returns the queue's head request, or nil when the queue is
// empty. The caller holds g.mu.
func (g *GroupScheduler) queueHeadOf(queue flowcontrol.FlowQueueAccessor) *queueHead {
	if queue == nil {
		return nil
	}
	item := queue.Peek()
	if item == nil {
		return nil
	}
	request := item.OriginalRequest().InferenceRequest()
	if request == nil {
		return nil
	}
	head := &queueHead{queue: queue, enqueued: item.EnqueueTime()}
	blocks, ok := fwksched.ReadRequestAttribute[promptBlocks](request, promptBlocksKey)
	if !ok {
		return head
	}
	s, t := g.findOrCreateThread(request)
	if t == nil {
		return head
	}
	head.tracked, head.blocks, head.session, head.thread = true, blocks, s, t
	return head
}

// Saturation reports the pool as never saturated. The group holds requests
// back in Pick; a saturation of 1 or more would stop flow control from
// dispatching any request, those of admitted sessions included.
func (g *GroupScheduler) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	return 0
}
