# CS592 evaluation plan

## Contribution

Extend llama-throughput-lab from a throughput sweep into a selector that
maximizes streaming server throughput subject to P95 time-to-first-token
(TTFT) and per-process GPU-memory limits. The added workload-shift mode
requires a configuration to meet those limits on both a normal and a
long-prompt-heavy training scenario, then checks two untouched validation
scenarios. This is a project-specific contribution; no claim of being the
first workload-aware tuner is made.

## Questions

1. How close does a bounded search get to the best feasible full-grid choice,
   and how many server runs does it save?
2. Does selection on one prompt mix violate the TTFT limit when the mix shifts?
   Does adding a stress scenario reduce those violations?
3. How do llama.cpp defaults and Dyno's suggested batch settings perform on
   the same streaming workloads and constraints?
4. Can a `q8_0` GPU KV cache make an eight-slot configuration fit the memory
   limit while preserving TTFT, throughput, and model quality?
5. How much of the auto-versus-explicit slot performance difference comes
   from llama-server enabling unified KV cache in auto mode?

## Controlled setup

- One fixed GGUF model and one A40 GPU per comparison. Record model SHA-256,
  llama.cpp commit, GPU name, driver/CUDA version, and exact commands.
- Hold the per-request generation length, prompt-cache policy, warmups,
  total-context sizing rule, KV layout, and request arrival schedule fixed.
  Explicit-slot candidates use `--kv-unified` when compared with automatic
  slots; report partitioned KV as a separate ablation.
- Use UltraChat 200k prompt text with disjoint train, stress, normal held-out,
  and shifted held-out samples. Document that arrivals are synthetic and
  UltraChat is generated conversational data, not real serving traffic.
- Normal mix: 30% long prompts. Shifted mix: 60% long prompts. Calibrate the
  word bands against the model tokenizer and keep every prompt within the
  configured context pool.
- Set TTFT and memory bounds after a small calibration run and before
  evaluating the search methods. Study at least a tight, medium, and loose
  TTFT bound. Report any infeasible scenario as such.

## Methods and baselines

| Method | Selection information | Purpose |
| --- | --- | --- |
| llama.cpp defaults | No explicit slot/batch/micro-batch flags | Deployment baseline |
| Dyno batch settings | Dyno's batch/micro-batch/thread recommendation, auto slots | Microbenchmark tuner baseline; list which settings were applied |
| Throughput-only grid | All grid configurations, ignoring SLO limits during selection | Shows cost of ignoring user latency and memory |
| Full SLO grid | All grid configurations under both limits | Empirical reference |
| Bounded selector | Up to 12 distinct configurations | Search efficiency |
| Bounded selector + stress | Up to 12 configurations, then stress testing of training-feasible candidates | Workload-shift robustness |

The last two methods are an ablation: the only change is the stress-scenario
constraint. The held-out traces are not used to select configurations.

## Measurements

For each choice, report confirmed and held-out throughput, P95 TTFT, peak
process GPU memory, request errors, and SLO violation rate. Count **all**
server runs, including screening, stress, confirmation, and validation.
Because separate replays can reverse small throughput differences, report
raw means and variability; ratios above 1 are measurement estimates, not
proof of exceeding a true optimum. Alternate the final two selected
configurations on the same held-out trace when differences are small.

## Practical gates

1. Generate and inspect trace manifest; verify four disjoint sets and input
   lengths before spending GPU time.
2. Smoke-test one default server and one tuned command on the new trace.
3. Calibrate limits; run bounded and grid with identical inputs and unified
   KV layout when comparing against stock defaults.
4. Add stress-aware selection and the baseline commands.
5. Repeat the held-out comparison and produce a results table and plots.
6. In a separate KV-precision study, pilot symmetric `f16` and `q8_0` K/V
   caches with Flash Attention forced on for both. If the CUDA path works,
   compare normal/stress serving metrics and run a fixed-corpus quality check.
   Only then expand the bounded-versus-grid search across cache precision.
