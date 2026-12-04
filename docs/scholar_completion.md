# Finish the remaining Scholar comparisons

This runbook uses development traces only. Keep the fixed final test reports
in `results/final-paired/` untouched. The research log is the authority for
the chosen configuration, existing results, and caveats.

## 1. Copy the new runner from the Mac

Run on the Mac, replacing only the login hostname if needed:

```bash
scp /path/to/llama-server-slo-selector/scripts/run_completion_experiments.py \
  YOUR_USERNAME@YOUR_SCHOLAR_LOGIN:$PROJECT_ROOT/llama-throughput-lab/scripts/
```

## 2. Run the throughput-only and paired stress ablation

From a Scholar login node, allocate an A40 if one is not already allocated:

```bash
sinteractive -A scholar -p gpu -q normal --gres=gpu:1 -C A40 \
  --cpus-per-task=8 --time=01:30:00
```

Inside the allocated shell:

```bash
module load cuda
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$RCAC_SCRATCH/cs592/llama-throughput-lab" || exit 1
mkdir -p results/completion
{
  date
  hostname
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  git -C "$RCAC_SCRATCH/cs592/llama.cpp" rev-parse HEAD
  sha256sum "$RCAC_SCRATCH/cs592/models/qwen2.5-7b-instruct-q4_k_m.gguf"
} > results/completion/environment.txt
python3 scripts/run_completion_experiments.py --dry-run
python3 scripts/run_completion_experiments.py
```

The fixed throughput-only baseline uses the maximum-throughput candidate
from the existing 48-candidate full-grid screen: eight slots, batch and
microbatch 512, f16 K/V, Flash Attention on, unified KV. It should be
evaluated despite exceeding the 5,300-MiB budget in the earlier screening
run; report actual feasibility from the new JSON.

The no-stress and stress-aware searches use the same bounded 12-candidate
grid, development training trace, limits, and validation traces, on the
same allocation. The only intended difference is whether the long-prompt
stress trace is a selection constraint. They may choose the same setting;
report that honestly. These comparisons use 16 generated tokens and three
validation repeats. Outputs are `results/completion/throughput-only.json`,
`results/completion/no-stress.json`, and
`results/completion/stress-aware.json`. The runner stops before overwriting
an existing report; use `--only` to rerun one experiment after preserving
its earlier output.

## 3. Check a tighter latency limit

The saved full-grid trials already give post-hoc feasibility counts at
3.0, 4.0, 4.5, 5.0, and 6.5 seconds. To directly test how the bounded
selector behaves when the limit is tight, run a paired no-stress and
stress-aware comparison at 4.0 seconds in a separate output directory.
The full-grid screens found no candidate feasible on both training
scenarios at 4.0 seconds, so a stress-aware result with no winner would
be a valid finding.

```bash
cd "$RCAC_SCRATCH/cs592/llama-throughput-lab" || exit 1
python3 scripts/run_completion_experiments.py --only no-stress \
  --ttft-limit-s 4.0 --output-dir results/completion/ttft4
python3 scripts/run_completion_experiments.py --only stress-aware \
  --ttft-limit-s 4.0 --output-dir results/completion/ttft4
```

These runs are optional if GPU time is limited. The post-hoc full-grid
analysis remains a measured, clearly labeled SLO sensitivity result.

Copy the reports back to the Mac:

```bash
scp -r YOUR_USERNAME@YOUR_SCHOLAR_LOGIN:$PROJECT_ROOT/llama-throughput-lab/results/completion \
  /path/to/llama-server-slo-selector/results-scholar/
```

## 4. Dyno baseline

Dyno 1.5.0 documents Python 3.11+ and a GPU-enabled `llama-bench` binary as
prerequisites. The earlier Scholar login shell used Python 3.9. RCAC's
Scholar documentation now provides the `uv` module, which can manage a
Python 3.12 environment in user scratch. On a Scholar login node, run:

```bash
module load uv
uv venv "$RCAC_SCRATCH/cs592/dyno-venv" --python 3.12
source "$RCAC_SCRATCH/cs592/dyno-venv/bin/activate"
uv pip install llama-dyno==1.5.0
dyno --help
```

Inside the A40 allocation, load CUDA and the same environment, then build
the matching CUDA `llama-bench` binary and run Dyno:

```bash
module load cuda uv
source "$RCAC_SCRATCH/cs592/dyno-venv/bin/activate"
cmake --build "$RCAC_SCRATCH/cs592/llama.cpp/build-system-gcc" --target llama-bench -j 8
export PATH="$RCAC_SCRATCH/cs592/llama.cpp/build-system-gcc/bin:$PATH"
cd "$RCAC_SCRATCH/cs592/llama-throughput-lab" || exit 1
mkdir -p results/completion
dyno detect > results/completion/dyno-detect.txt 2>&1
dyno tune "$RCAC_SCRATCH/cs592/models/qwen2.5-7b-instruct-q4_k_m.gguf" --quick \
  > results/completion/dyno-tune.txt 2>&1
dyno report "$RCAC_SCRATCH/cs592/models/qwen2.5-7b-instruct-q4_k_m.gguf" \
  > results/completion/dyno-report.txt 2>&1
```

The copied report was inspected on 2026-11-26. `dyno tune --quick` chose
batch 512, but `dyno report` launched a new thorough tune and its final
recommendation was f16 K/V, Flash Attention on, logical batch 4096,
microbatch 512, ngl 99, and automatic threads. Use the final thorough
report as the declared Dyno baseline. `--n-gpu-layers all` in our evaluator
offloads the full 7B model, equivalent in effect to ngl 99 here. Leave
`--parallel` and `--kv-unified` unspecified so the server chooses its
normal automatic slot count and KV layout, then record resolved slots.

Inside an A40 allocation with CUDA loaded, run from the lab directory:

```bash
python3 scripts/evaluate_fixed_server.py \
  --server-bin "$RCAC_SCRATCH/cs592/llama.cpp/build-system-gcc/bin/llama-server" \
  --model "$RCAC_SCRATCH/cs592/models/qwen2.5-7b-instruct-q4_k_m.gguf" \
  --trace results/ultrachat-traces/train.jsonl \
  --validation-trace results/ultrachat-traces/heldout.jsonl \
  --shifted-validation-trace results/ultrachat-traces/heldout_shift.jsonl \
  --context-size 8192 --n-predict 16 --validation-repeats 3 \
  --ttft-limit-s 6.5 --memory-limit-mib 5300 \
  --label dyno-thorough \
  --server-option=--batch-size=4096 \
  --server-option=--ubatch-size=512 \
  --server-option=--cache-type-k=f16 \
  --server-option=--cache-type-v=f16 \
  --server-option=--flash-attn=on \
  --output results/completion/dyno-server.json
```

Dyno tunes with `llama-bench`, so compare its server recommendation using
the streaming evaluator; do not compare its microbenchmark tokens/s with
concurrent server throughput. Batch 4096 lies outside our 48-candidate
grid, which must be disclosed. Do not run `dyno submit`, which publishes
results externally.

Sources: Dyno's project page (https://pypi.org/project/llama-dyno/) and
RCAC's Scholar uv guide
(https://docs.rcac.purdue.edu/userguides/scholar/run_jobs/python_uv/).
