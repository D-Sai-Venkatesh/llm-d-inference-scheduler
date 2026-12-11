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
	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

// Labels of seatsGivenUp: what gave up the seat, and why room was needed.
const (
	victimIdleThread    = "idle_thread"
	victimQuantumDone   = "quantum_done"
	victimMidQuantum    = "mid_quantum"
	triggerWaiting      = "waiting_session"
	triggerNewThread    = "new_thread"
	triggerOverBudget   = "over_budget"
	metricNamePrefix    = "group_scheduler_"
	metricPluginLabel   = "plugin"
	metricPodLabel      = "pod"
	metricVictimLabel   = "victim"
	metricTriggerLabel  = "trigger"
	metricHelpStability = compbasemetrics.ALPHA
)

// metrics are the plugin's own metrics, labeled with its instance name. The
// gauges of the pods and of the admitted sessions are read from the
// scheduler's state when they are collected.
type metrics struct {
	admissions        prometheus.Counter
	claims            prometheus.Counter
	seatsGivenUp      *prometheus.CounterVec
	untrackedRequests prometheus.Counter
	reapedRequests    prometheus.Counter
	offSeatRequests   prometheus.Counter
	expiredHolds      prometheus.Counter
	waitingSessions   prometheus.Gauge
	state             *stateCollector
}

func newMetrics(g *GroupScheduler, instance string) *metrics {
	labels := prometheus.Labels{metricPluginLabel: instance}
	counter := func(name, help string) prometheus.Counter {
		return prometheus.NewCounter(prometheus.CounterOpts{
			Subsystem:   metricsutil.LLMDRouterEndpointPickerSubsystem,
			Name:        metricNamePrefix + name,
			Help:        metricsutil.HelpMsgWithStability(help, metricHelpStability),
			ConstLabels: labels,
		})
	}
	gauge := func(name, help string) *prometheus.Desc {
		return prometheus.NewDesc(
			prometheus.BuildFQName("", metricsutil.LLMDRouterEndpointPickerSubsystem, metricNamePrefix+name),
			metricsutil.HelpMsgWithStability(help, metricHelpStability), []string{metricPodLabel}, labels)
	}
	return &metrics{
		admissions: counter("admissions_total", "Sessions seated from the admission queue."),
		claims:     counter("claims_total", "Pods claimed by a thread that fit on no pod, to make room for it there."),
		seatsGivenUp: prometheus.NewCounterVec(prometheus.CounterOpts{
			Subsystem:   metricsutil.LLMDRouterEndpointPickerSubsystem,
			Name:        metricNamePrefix + "seats_given_up_total",
			Help:        metricsutil.HelpMsgWithStability("Seat give-ups, by what gave up and why room was needed; a session leaving as a whole counts once.", metricHelpStability),
			ConstLabels: labels,
		}, []string{metricVictimLabel, metricTriggerLabel}),
		untrackedRequests: counter("untracked_requests_total", "Requests that carry no prompt token ids, which the group neither admits nor counts."),
		reapedRequests:    counter("reaped_requests_total", "Requests taken as lost: counted as running for the running request timeout without an end."),
		offSeatRequests:   counter("off_seat_requests_total", "Requests sent to a pod other than their thread's seat."),
		expiredHolds: counter("expired_holds_total",
			"GPU space held for a turn whose probe the P/D decider refused, given back because no call of the turn came for the idle time."),
		waitingSessions: prometheus.NewGauge(prometheus.GaugeOpts{
			Subsystem:   metricsutil.LLMDRouterEndpointPickerSubsystem,
			Name:        metricNamePrefix + "waiting_sessions",
			Help:        metricsutil.HelpMsgWithStability("Sessions with a request waiting for a seat, at the last dispatch decision.", metricHelpStability),
			ConstLabels: labels,
		}),
		state: &stateCollector{
			g:                   g,
			seatedBlocks:        gauge("seated_blocks", "CPU tier blocks promised to the threads seated on the pod."),
			seatBudgetBlocks:    gauge("seat_budget_blocks", "CPU tier blocks the threads seated on the pod may take."),
			runningBlocks:       gauge("running_blocks", "GPU blocks of the requests running on the pod, and of the turns holding space there."),
			runningBudgetBlocks: gauge("running_budget_blocks", "GPU blocks the requests running on the pod may take."),
			seatedThreads:       gauge("seated_threads", "Threads seated on the pod."),
			runningRequests:     gauge("running_requests", "Requests running on the pod, and turns holding space there."),
			admittedSessions: prometheus.NewDesc(
				prometheus.BuildFQName("", metricsutil.LLMDRouterEndpointPickerSubsystem, metricNamePrefix+"admitted_sessions"),
				metricsutil.HelpMsgWithStability("Sessions holding at least one seat.", metricHelpStability), nil, labels),
		},
	}
}

// collectors returns every collector to register.
func (m *metrics) collectors() []prometheus.Collector {
	return []prometheus.Collector{m.admissions, m.claims, m.seatsGivenUp, m.untrackedRequests, m.reapedRequests,
		m.offSeatRequests, m.expiredHolds, m.waitingSessions, m.state}
}

// stateCollector reports the gauges read from the scheduler's state.
type stateCollector struct {
	g                   *GroupScheduler
	seatedBlocks        *prometheus.Desc
	seatBudgetBlocks    *prometheus.Desc
	runningBlocks       *prometheus.Desc
	runningBudgetBlocks *prometheus.Desc
	seatedThreads       *prometheus.Desc
	runningRequests     *prometheus.Desc
	admittedSessions    *prometheus.Desc
}

func (c *stateCollector) Describe(ch chan<- *prometheus.Desc) {
	for _, d := range []*prometheus.Desc{c.seatedBlocks, c.seatBudgetBlocks, c.runningBlocks, c.runningBudgetBlocks,
		c.seatedThreads, c.runningRequests, c.admittedSessions} {
		ch <- d
	}
}

func (c *stateCollector) Collect(ch chan<- prometheus.Metric) {
	g := c.g
	g.mu.Lock()
	defer g.mu.Unlock()
	for id, p := range g.pods {
		for desc, v := range map[*prometheus.Desc]int{
			c.seatedBlocks:        p.seatedSpace.numBlocksUsed(),
			c.seatBudgetBlocks:    g.maxBlocksForSeatedThreads(p),
			c.runningBlocks:       p.runningSpace.numBlocksUsed(),
			c.runningBudgetBlocks: g.maxBlocksForRunningRequests(p),
			c.seatedThreads:       len(p.seatedThreads),
			c.runningRequests:     p.numRunningRequests,
		} {
			ch <- prometheus.MustNewConstMetric(desc, prometheus.GaugeValue, float64(v), id.Name)
		}
	}
	admitted := 0
	for _, s := range g.sessions {
		if s.isAdmitted() {
			admitted++
		}
	}
	ch <- prometheus.MustNewConstMetric(c.admittedSessions, prometheus.GaugeValue, float64(admitted))
}
