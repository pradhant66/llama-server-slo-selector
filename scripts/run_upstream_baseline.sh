#!/usr/bin/env bash
# Run on one Scholar A40 from the project checkout.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
scratch=${RCAC_SCRATCH:?Run inside your Scholar allocation}
server="$scratch/cs592/llama.cpp/build-system-gcc/bin/llama-server"
model="$scratch/cs592/models/qwen2.5-7b-instruct-q4_k_m.gguf"
commit=60bf3e88170ca97c4f4a0dd2e57e64ea200e5599
dev=results/ultrachat-traces
mkdir -p "$project/results"
out=$(mktemp -d "$project/results/upstream-baseline.XXXXXX")
printf 'Results directory: %s\n' "$out"
for f in "$server" "$model" "$dev/train.jsonl" "$dev/heldout.jsonl" "$dev/heldout_shift.jsonl"; do
  test -f "$f" || { printf 'Missing: %s\n' "$f" >&2; exit 1; }
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee "$out/gpu.txt"
command -v "${NGINX_BIN:-nginx}" >/dev/null || {
  echo 'The upstream sweep requires nginx. Set NGINX_BIN to an available nginx executable.' >&2
  exit 1
}

# Run a byte-for-byte snapshot, including the upstream server helpers.
upstream="$out/upstream-source"
if git -C "$project" cat-file -e "$commit^{commit}" 2>/dev/null; then
  mkdir "$upstream"
  git -C "$project" archive "$commit" | tar -x -C "$upstream"
else
  git clone --no-checkout https://github.com/alexziskind1/llama-throughput-lab.git "$upstream"
  git -C "$upstream" checkout --detach "$commit"
fi
printf '%s\n' "$commit" > "$out/upstream-commit.txt"
git -C "$scratch/cs592/llama.cpp" rev-parse HEAD > "$out/llama-cpp-commit.txt"

export UPSTREAM_REAL_LLAMA_SERVER="$server"
export UPSTREAM_LLAMA_SERVER_LOG="$out/llama-server.log"
launcher="$out/llama-server-compat"
cat > "$launcher" <<'COMPAT'
#!/usr/bin/env bash
set -euo pipefail
args=()
for arg in "$@"; do
  case "$arg" in
    --ubatch) arg=--ubatch-size ;;
    --ubatch=*) arg="--ubatch-size=${arg#*=}" ;;
  esac
  args+=("$arg")
done
exec "$UPSTREAM_REAL_LLAMA_SERVER" "${args[@]}" >> "$UPSTREAM_LLAMA_SERVER_LOG" 2>&1
COMPAT
chmod u+x "$launcher"
export LLAMA_SERVER_BIN="$launcher" LLAMA_MODEL_PATH="$model"
export LLAMA_INSTANCES_LIST=1 LLAMA_PARALLEL_LIST=1,2,4,8
export LLAMA_BATCH_LIST=512,1024,2048 LLAMA_UBATCH_LIST=256,512
export LLAMA_CONCURRENCY_LIST=8 LLAMA_NUM_REQUESTS=60 LLAMA_N_PREDICT=16
export LLAMA_CTXSIZE_PER_SESSION=2048 LLAMA_TEMPERATURE=0 LLAMA_WARMUP_REQUESTS=2
export LLAMA_SERVER_HOST=127.0.0.1 LLAMA_CONTINUE_ON_ERROR=0
export LLAMA_PROMPT='Share three optimization tips for model serving.'
read -r LLAMA_SERVER_BASE_PORT LLAMA_NGINX_PORT < <(python3 - <<'PY'
import socket
with socket.socket() as server, socket.socket() as proxy:
    server.bind(("127.0.0.1", 0))
    proxy.bind(("127.0.0.1", 0))
    print(server.getsockname()[1], proxy.getsockname()[1])
PY
)
export LLAMA_SERVER_BASE_PORT LLAMA_NGINX_PORT

# Upstream exposes cache type as a fixed server flag, so sweep once per format.
for cache in f16 q8_0; do
  export LLAMA_RESULTS_DIR="$out/$cache"
  export LLAMA_SERVER_ARGS="--n-gpu-layers,all,--fit,off,--flash-attn,on,--kv-unified,--cache-type-k,$cache,--cache-type-v,$cache"
  (cd "$upstream" && python3 scripts/full_sweep.py) 2>&1 | tee "$out/upstream-$cache.log"
done

# Stage two compares the upstream winner and our frozen selection on the
# same mixed-prompt streaming workload. Each executable is unmodified.
read -r slots batch ubatch cache < <(python3 - "$out" <<'PY'
import csv
import sys
from pathlib import Path
root = Path(sys.argv[1])
winners = []
for cache in ("f16", "q8_0"):
    path, = (root / cache / "full_sweep").glob("*.csv")
    with path.open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 24 or any(int(row["errors"]) or int(row["total_tokens"]) <= 0 for row in rows):
        sys.exit(f"Incomplete or failed sweep: {path}")
    # The log records the winner using upstream's unrounded internal ranking.
    line, = [line for line in (root / f"upstream-{cache}.log").read_text().splitlines() if line.startswith("best ")]
    winner = dict(item.split("=") for item in line.split()[1:])
    winners.append((float(winner["throughput_tps"]), winner, cache))
if winners[0][0] == winners[1][0]:
    print("Warning: cache sweeps tied at the reported precision. Using f16 for replay.", file=sys.stderr)
_, winner, cache = max(winners, key=lambda item: item[0])
print(winner["parallel"], winner["batch"], winner["ubatch"], cache)
PY
)
[[ "$slots" =~ ^[1248]$ && "$batch" =~ ^(512|1024|2048)$ &&
   "$ubatch" =~ ^(256|512)$ && "$cache" =~ ^(f16|q8_0)$ ]]
printf 'Upstream winner: slots=%s batch=%s ubatch=%s cache=%s\n' "$slots" "$batch" "$ubatch" "$cache" | tee "$out/winner.txt"

replay() {
  local label=$1 slots=$2 batch=$3 ubatch=$4 cache=$5
  python3 scripts/evaluate_fixed_server.py \
    --server-bin "$server" --model "$model" --label "$label" \
    --trace "$dev/train.jsonl" --validation-trace "$dev/heldout.jsonl" \
    --shifted-validation-trace "$dev/heldout_shift.jsonl" \
    --context-size "$((slots * 2048))" --n-predict 16 --validation-repeats 3 \
    --server-option="--parallel=$slots" --server-option="--batch-size=$batch" \
    --server-option="--ubatch-size=$ubatch" --server-option="--cache-type-k=$cache" \
    --server-option="--cache-type-v=$cache" --server-option=--flash-attn=on \
    --server-option=--kv-unified --ttft-limit-s 6.5 --memory-limit-mib 5300 \
    --output "$out/$label.json"
}
replay upstream-a "$slots" "$batch" "$ubatch" "$cache"
replay selected-a 8 512 512 q8_0
replay selected-b 8 512 512 q8_0
replay upstream-b "$slots" "$batch" "$ubatch" "$cache"
printf 'Completed: %s\n' "$out"
