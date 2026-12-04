#!/usr/bin/env python3
"""Run the remaining development-trace Scholar baselines on one GPU.

This never uses the fresh final traces for selection. Load CUDA and start an
A40 allocation before running it. Results go to results/completion/.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def command_for(name: str, server: Path, model: Path, output: Path,
                ttft_limit_s: float) -> list[str]:
    common = [
        "--server-bin", str(server), "--model", str(model),
        "--trace", "results/ultrachat-traces/train.jsonl",
        "--validation-trace", "results/ultrachat-traces/heldout.jsonl",
        "--shifted-validation-trace", "results/ultrachat-traces/heldout_shift.jsonl",
        "--ttft-limit-s", str(ttft_limit_s), "--memory-limit-mib", "5300",
        "--n-predict", "16", "--validation-repeats", "3",
        "--output", str(output),
    ]
    if name == "throughput-only":
        return [
            sys.executable, "scripts/evaluate_fixed_server.py", *common,
            "--label", "throughput-only-grid-screen-winner",
            "--context-size", "16384",
            "--server-option=--parallel=8",
            "--server-option=--batch-size=512",
            "--server-option=--ubatch-size=512",
            "--server-option=--cache-type-k=f16",
            "--server-option=--cache-type-v=f16",
            "--server-option=--flash-attn=on",
            "--server-option=--kv-unified",
        ]
    if name in ("no-stress", "stress-aware"):
        command = [
            sys.executable, "scripts/slo_selector.py", *common,
            "--parallel", "1,2,4,8", "--batch-size", "512,1024,2048",
            "--ubatch-size", "256,512", "--cache-types", "f16,q8_0",
            "--flash-attn", "on", "--kv-unified", "--strategy", "bounded",
            "--trial-budget", "12", "--screen-requests", "30",
            "--full-requests", "60", "--finalists", "3",
        ]
        if name == "stress-aware":
            command.extend(("--stress-trace", "results/ultrachat-traces/stress.jsonl"))
        return command
    raise ValueError(f"unknown experiment: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("throughput-only", "no-stress",
                                           "stress-aware", "all"),
                        default="all")
    parser.add_argument("--server-bin", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/completion")
    parser.add_argument("--ttft-limit-s", type=float, default=6.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scratch = os.environ.get("RCAC_SCRATCH")
    if not scratch and (args.server_bin is None or args.model is None):
        parser.error("set RCAC_SCRATCH or pass both --server-bin and --model")
    base = Path(scratch) / "cs592" if scratch else None
    server = args.server_bin or base / "llama.cpp/build-system-gcc/bin/llama-server"
    model = args.model or base / "models/qwen2.5-7b-instruct-q4_k_m.gguf"
    if args.ttft_limit_s <= 0:
        parser.error("--ttft-limit-s must be positive")
    names = (("throughput-only", "no-stress", "stress-aware")
             if args.only == "all" else (args.only,))
    for name in names:
        command = command_for(name, server, model, args.output_dir / f"{name}.json",
                              args.ttft_limit_s)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        if not server.is_file() or not model.is_file():
            parser.error("server binary and model must exist on this machine")
        gpu_check = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if gpu_check.returncode != 0 or not gpu_check.stdout.strip():
            parser.error("no visible GPU; run inside the Scholar A40 allocation")
        if not (ROOT / "results/ultrachat-traces/train.jsonl").is_file():
            parser.error("development traces are missing from results/ultrachat-traces")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if (args.output_dir / f"{name}.json").exists():
            parser.error(f"{name}.json already exists; move it before rerunning")
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
