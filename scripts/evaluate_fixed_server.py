#!/usr/bin/env python3
"""Evaluate one llama-server command on training and held-out traces.

Leave --server-option unset to measure llama.cpp's own batching and slot
defaults. Pass Dyno's recommended flags through --server-option to measure its
server-level performance using the same streaming workload and SLO checks.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.slo_selector import (  # noqa: E402
    ProcessMemorySampler, TraceRequest, load_trace, replay,
    stream_completion, trace_digest,
)
from tests.llama_server_test_utils import (  # noqa: E402
    _pick_port, _wait_for_completion_ready, _wait_for_server,
)


def fixed_command(args: argparse.Namespace, port: int) -> list[str]:
    # llama-server accepts a separate flag and value for these options, while
    # argparse's repeated --server-option syntax is easier to write as one
    # --flag=value item. Expand that form before launching the process.
    options = []
    for option in args.server_option or []:
        if option.startswith("--") and "=" in option:
            flag, value = option.split("=", 1)
            if not value:
                raise ValueError(f"server option {flag} needs a value")
            options.extend((flag, value))
        else:
            options.append(option)
    reserved = ("--model", "--host", "--port", "--ctx-size")
    if any(option in reserved for option in options):
        raise ValueError("server options cannot override model, host, port, or context size")
    return [
        args.server_bin, "--host", "127.0.0.1", "--port", str(port),
        "--model", args.model, "--ctx-size", str(args.context_size),
        "--n-gpu-layers", "all", "--fit", "off",
        *options,
    ]


@contextlib.contextmanager
def raw_server(args: argparse.Namespace):
    port = _pick_port(allow_env_port=False)
    command = fixed_command(args, port)
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, text=True)
        try:
            _wait_for_server("127.0.0.1", port, process=process)
            _wait_for_completion_ready("127.0.0.1", port, process=process)
            yield process, f"http://127.0.0.1:{port}", command
        except (OSError, ValueError, RuntimeError) as exc:
            log.flush()
            log.seek(0)
            tail = log.read()[-2000:]
            raise RuntimeError(f"{exc}\nllama-server log tail:\n{tail}") from exc
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def server_props(base_url: str) -> dict:
    try:
        with urllib.request.urlopen(f"{base_url}/props", timeout=5) as response:
            props = json.load(response)
        settings = props.get("default_generation_settings") or {}
        total_slots = props.get("total_slots")
        total_context = settings.get("n_ctx")
        return {
            "total_slots": total_slots,
            "total_context_tokens": total_context,
        }
    except (OSError, ValueError):
        return {
            "total_slots": None,
            "total_context_tokens": None,
        }


def run_once(args: argparse.Namespace, trace: list[TraceRequest], phase: str) -> tuple[dict, dict, list[str]]:
    with raw_server(args) as (process, base_url, command):
        props = server_props(base_url)
        with ProcessMemorySampler(process.pid) as memory:
            for _ in range(args.warmup_requests):
                result = stream_completion(
                    base_url, TraceRequest("warmup", 0), time.monotonic(),
                    args.n_predict, args.timeout_s,
                )
                if result.error:
                    raise RuntimeError(f"warmup failed: {result.error}")
            trial = replay(base_url, trace, None, phase, args.n_predict, args.timeout_s)
        trial = dataclasses.replace(trial, peak_gpu_mib=memory.peak_mib)
    return dataclasses.asdict(trial), props, command


def evaluate(args: argparse.Namespace) -> dict:
    if not Path(args.server_bin).is_file() or not Path(args.model).is_file():
        raise FileNotFoundError("supply an existing --server-bin and --model")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi is required to enforce the GPU memory limit")
    if args.context_size < 1 or args.n_predict < 1 or args.validation_repeats < 1:
        raise ValueError("context size, output tokens, and validation repeats must be positive")
    training = load_trace(Path(args.trace))
    heldout = load_trace(Path(args.validation_trace))
    shifted = (
        load_trace(Path(args.shifted_validation_trace))
        if args.shifted_validation_trace else None
    )
    if any(len(trace) > 512 for trace in (training, heldout, shifted) if trace is not None):
        raise ValueError("each trace is limited to 512 requests")
    trace_sets = [set(item.prompt for item in trace)
                  for trace in (training, heldout, shifted) if trace is not None]
    if any(trace_sets[i] & trace_sets[j] for i in range(len(trace_sets))
           for j in range(i + 1, len(trace_sets))):
        raise ValueError("baseline traces must have disjoint prompts")
    train, props, command = run_once(args, training, "train")
    heldout_trials = [
        run_once(args, heldout, f"heldout_{index + 1}")[0]
        for index in range(args.validation_repeats)
    ]
    shifted_trials = [
        run_once(args, shifted, f"heldout_shift_{index + 1}")[0]
        for index in range(args.validation_repeats)
    ] if shifted is not None else []
    return {
        "label": args.label,
        "model": str(Path(args.model).resolve()),
        "server_bin": str(Path(args.server_bin).resolve()),
        "server_command": shlex.join(command),
        "context_size": args.context_size,
        "server_options": args.server_option or [],
        "resolved_server_props": props,
        "training_trace": args.trace,
        "training_trace_sha256": trace_digest(training),
        "heldout_trace": args.validation_trace,
        "heldout_trace_sha256": trace_digest(heldout),
        "shifted_heldout_trace": args.shifted_validation_trace,
        "shifted_heldout_trace_sha256": trace_digest(shifted) if shifted else None,
        "limits": {"p95_ttft_s": args.ttft_limit_s, "peak_gpu_mib": args.memory_limit_mib},
        "train": train,
        "train_feasible": feasible_trial_dict(train, args),
        "heldout_replays": heldout_trials,
        "heldout_feasible": all(feasible_trial_dict(trial, args) for trial in heldout_trials),
        "shifted_heldout_replays": shifted_trials,
        "shifted_heldout_feasible": (
            all(feasible_trial_dict(trial, args) for trial in shifted_trials)
            if shifted_trials else None
        ),
        "server_runs": 1 + len(heldout_trials) + len(shifted_trials),
    }


def feasible_trial_dict(trial: dict, args: argparse.Namespace) -> bool:
    return (
        trial["errors"] == 0 and trial["p95_ttft_s"] is not None
        and trial["p95_ttft_s"] <= args.ttft_limit_s
        and trial["peak_gpu_mib"] is not None
        and trial["peak_gpu_mib"] <= args.memory_limit_mib
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--validation-trace", required=True)
    parser.add_argument("--shifted-validation-trace")
    parser.add_argument("--label", default="llama-defaults")
    parser.add_argument("--server-option", action="append",
                        help="one raw flag, e.g. --server-option=--batch-size=1024")
    parser.add_argument("--context-size", type=int, default=8192)
    parser.add_argument("--ttft-limit-s", type=float, required=True)
    parser.add_argument("--memory-limit-mib", type=float, required=True)
    parser.add_argument("--n-predict", type=int, default=16)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--validation-repeats", type=int, default=3)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--output", type=Path, default=Path("results/fixed-server.json"))
    args = parser.parse_args()
    try:
        report = evaluate(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.label}: train P95={report['train']['p95_ttft_s']} "
        f"throughput={report['train']['throughput_tps']:.2f} "
        f"memory={report['train']['peak_gpu_mib']} "
        f"heldout_feasible={report['heldout_feasible']}"
    )
    print(f"Resolved slots: {report['resolved_server_props']['total_slots']}")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
