#!/usr/bin/env python3
"""Select a llama-server configuration under TTFT and GPU-memory limits.

This extends llama-throughput-lab's single-server launcher. It uses only the
Python standard library; NVIDIA memory sampling uses the nvidia-smi CLI.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.llama_server_test_utils import start_llama_server  # noqa: E402


@dataclasses.dataclass(frozen=True, order=True)
class Candidate:
    parallel: int
    batch_size: int
    ubatch_size: int
    cache_type: str = "f16"


@dataclasses.dataclass(frozen=True)
class TraceRequest:
    prompt: str
    arrival_s: float


@dataclasses.dataclass(frozen=True)
class RequestResult:
    ttft_s: float | None
    tokens: int
    started_s: float
    completed_s: float
    error: str | None = None


@dataclasses.dataclass(frozen=True)
class Trial:
    candidate: Candidate | None
    phase: str
    p95_ttft_s: float | None
    throughput_tps: float
    peak_gpu_mib: float | None
    errors: int
    requests: int
    elapsed_s: float
    error_message: str | None = None


def parse_positive_ints(raw: str) -> list[int]:
    values = [int(piece.strip()) for piece in raw.split(",") if piece.strip()]
    if not values or any(value <= 0 for value in values):
        raise ValueError("candidate lists must contain positive integers")
    return sorted(set(values))


def parse_cache_types(raw: str) -> list[str]:
    values = sorted({piece.strip().lower() for piece in raw.split(",") if piece.strip()})
    if not values or any(value not in {"f16", "q8_0"} for value in values):
        raise ValueError("--cache-types must contain f16, q8_0, or both")
    return values


def make_grid(
    parallel: list[int], batch: list[int], ubatch: list[int],
    cache_types: list[str] | None = None,
) -> list[Candidate]:
    return [
        Candidate(p, b, u, cache_type)
        for p in parallel
        for b in batch
        for u in ubatch
        for cache_type in (cache_types or ["f16"])
        if u <= b
    ]


def synthetic_trace(count: int, seed: int, arrival_interval_s: float) -> list[TraceRequest]:
    if count < 1 or arrival_interval_s < 0:
        raise ValueError("count must be positive and arrival interval nonnegative")
    rng = random.Random(seed)
    # Roughly 70/30 short/long. The exact token count depends on the model.
    lengths = [128] * (count - round(0.30 * count)) + [1024] * round(0.30 * count)
    rng.shuffle(lengths)
    vocabulary = (
        "batching", "memory", "latency", "server", "request", "compute",
        "cache", "throughput", "model", "inference", "parallel", "token",
    )
    result = []
    for index, length in enumerate(lengths):
        words = [vocabulary[(index * 7 + offset) % len(vocabulary)] for offset in range(length)]
        prompt = f"Trace {seed} request {index}: " + " ".join(words)
        result.append(TraceRequest(prompt, index * arrival_interval_s))
    return result


def load_trace(path: Path) -> list[TraceRequest]:
    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item.get("prompt"), str) or not item["prompt"]:
            raise ValueError(f"{path}:{line_number}: prompt must be a nonempty string")
        arrival = float(item["arrival_s"])
        if not math.isfinite(arrival) or arrival < 0:
            raise ValueError(f"{path}:{line_number}: arrival_s must be nonnegative")
        result.append(TraceRequest(item["prompt"], arrival))
    if not result:
        raise ValueError(f"{path}: trace is empty")
    result.sort(key=lambda request: request.arrival_s)
    return result


def trace_digest(trace: list[TraceRequest]) -> str:
    content = json.dumps(
        [dataclasses.asdict(item) for item in trace],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot compute P95 from an empty sample")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _token_count(event: dict) -> int:
    tokens = event.get("tokens")
    if isinstance(tokens, list):
        return len(tokens)
    return 0


def stream_completion(
    base_url: str,
    request: TraceRequest,
    due_at: float,
    n_predict: int,
    timeout_s: float,
    clock: Callable[[], float] = time.monotonic,
) -> RequestResult:
    remaining = due_at - clock()
    if remaining > 0:
        time.sleep(remaining)
    started = clock()
    payload = {
        "prompt": request.prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
        "stream": True,
    }
    http_request = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    first_token = None
    streamed_tokens = 0
    final_tokens = None
    try:
        with urllib.request.urlopen(http_request, timeout=timeout_s) as response:
            for raw_line in response:
                if not raw_line.startswith(b"data: "):
                    continue
                data = raw_line[6:].strip()
                if not data or data == b"[DONE]":
                    continue
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                count = _token_count(event)
                streamed_tokens += count
                if first_token is None and (count > 0 or (event.get("content") and not event.get("stop"))):
                    first_token = clock()
                timings = event.get("timings")
                if isinstance(timings, dict) and "predicted_n" in timings:
                    final_tokens = int(timings["predicted_n"])
    except (OSError, ValueError, RuntimeError) as exc:
        return RequestResult(None, 0, started, clock(), str(exc))
    if first_token is None:
        return RequestResult(None, 0, started, clock(), "no generated token in stream")
    tokens = final_tokens if final_tokens is not None else streamed_tokens
    if tokens <= 0:
        return RequestResult(None, 0, started, clock(), "token count unavailable")
    return RequestResult(first_token - started, tokens, started, clock())


def parse_process_memory_csv(output: str, pid: int) -> float | None:
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or int(parts[0]) != pid:
            continue
        try:
            return float(parts[1].split()[0])
        except (ValueError, IndexError):
            return None
    return None


class ProcessMemorySampler:
    def __init__(self, pid: int, interval_s: float = 0.25):
        self.pid = pid
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True, capture_output=True, text=True, timeout=5,
                )
                memory = parse_process_memory_csv(result.stdout, self.pid)
                if memory is not None:
                    self.peak_mib = max(self.peak_mib or 0, memory)
            except (OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> ProcessMemorySampler:
        if shutil.which("nvidia-smi"):
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=6)


def summarize_replay(
    candidate: Candidate | None, phase: str, results: list[RequestResult], peak_mib: float | None
) -> Trial:
    successes = [result for result in results if result.error is None]
    errors = len(results) - len(successes)
    elapsed = (
        max(result.completed_s for result in results) - min(result.started_s for result in results)
        if results else 0.0
    )
    return Trial(
        candidate=candidate,
        phase=phase,
        p95_ttft_s=nearest_rank_p95([result.ttft_s for result in successes if result.ttft_s is not None])
        if successes else None,
        throughput_tps=sum(result.tokens for result in successes) / elapsed if elapsed > 0 else 0.0,
        peak_gpu_mib=peak_mib,
        errors=errors,
        requests=len(results),
        elapsed_s=elapsed,
        error_message=next((result.error for result in results if result.error), None),
    )


def replay(
    base_url: str, trace: list[TraceRequest], candidate: Candidate | None, phase: str,
    n_predict: int, timeout_s: float, peak_mib: float | None = None,
) -> Trial:
    # One waiting worker per scheduled arrival avoids client-side queueing.
    if len(trace) > 512:
        raise ValueError("trace is limited to 512 requests per replay")
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(trace)) as pool:
        futures = [
            pool.submit(stream_completion, base_url, request, t0 + request.arrival_s, n_predict, timeout_s)
            for request in trace
        ]
        results = [future.result() for future in futures]
    return summarize_replay(candidate, phase, results, peak_mib)


def feasible(trial: Trial, ttft_limit_s: float, memory_limit_mib: float) -> bool:
    return (
        trial.errors == 0
        and trial.p95_ttft_s is not None
        and trial.p95_ttft_s <= ttft_limit_s
        and trial.peak_gpu_mib is not None
        and trial.peak_gpu_mib <= memory_limit_mib
    )


def candidate_distance(left: Candidate, right: Candidate, grid: list[Candidate]) -> float:
    scales = (
        max(item.parallel for item in grid) - min(item.parallel for item in grid) or 1,
        max(item.batch_size for item in grid) - min(item.batch_size for item in grid) or 1,
        max(item.ubatch_size for item in grid) - min(item.ubatch_size for item in grid) or 1,
    )
    numeric_distance = sum(
        abs(a - b) / scale
        for a, b, scale in zip(
            (left.parallel, left.batch_size, left.ubatch_size),
            (right.parallel, right.batch_size, right.ubatch_size), scales,
        )
    )
    return numeric_distance + float(left.cache_type != right.cache_type)


def choose_next_candidate(
    grid: list[Candidate], tested: list[Trial], ttft_limit_s: float, memory_limit_mib: float
) -> Candidate:
    remaining = [candidate for candidate in grid if candidate not in {trial.candidate for trial in tested}]
    if not remaining:
        raise ValueError("all candidates have been tested")
    if not tested:
        return min(remaining)
    if len(tested) < min(6, len(grid)):
        return max(
            remaining,
            key=lambda candidate: (
                min(candidate_distance(candidate, trial.candidate, grid) for trial in tested),
                -candidate.parallel,
                -candidate.batch_size,
                -candidate.ubatch_size,
            ),
        )
    good = [trial for trial in tested if feasible(trial, ttft_limit_s, memory_limit_mib)]
    if good:
        anchor = max(good, key=lambda trial: trial.throughput_tps).candidate
    else:
        anchor = min(
            tested,
            key=lambda trial: (
                trial.errors > 0,
                float("inf") if trial.p95_ttft_s is None else trial.p95_ttft_s / ttft_limit_s,
                float("inf") if trial.peak_gpu_mib is None else trial.peak_gpu_mib / memory_limit_mib,
            ),
        ).candidate
    return min(
        remaining,
        key=lambda candidate: (
            candidate_distance(candidate, anchor, grid),
            -candidate.parallel,
            -candidate.batch_size,
            -candidate.ubatch_size,
        ),
    )


def server_command(
    server_bin: str, model: str, candidate: Candidate, context_per_slot: int,
    flash_attn: str = "auto", kv_unified: bool = False,
) -> list[str]:
    if candidate.cache_type != "f16" and flash_attn != "on":
        raise ValueError("quantized KV cache requires --flash-attn on")
    command = [
        server_bin, "--host", "127.0.0.1", "--model", model,
        "--parallel", str(candidate.parallel),
        "--ctx-size", str(context_per_slot * candidate.parallel),
        "--batch-size", str(candidate.batch_size),
        "--ubatch-size", str(candidate.ubatch_size),
    ]
    if flash_attn != "auto" or candidate.cache_type != "f16":
        command += [
            "--cache-type-k", candidate.cache_type,
            "--cache-type-v", candidate.cache_type,
        ]
    if flash_attn != "auto":
        command += ["--flash-attn", flash_attn]
    if kv_unified:
        command.append("--kv-unified")
    return command + ["--n-gpu-layers", "all", "--fit", "off"]


def run_candidate(
    candidate: Candidate, trace: list[TraceRequest], phase: str, args: argparse.Namespace
) -> Trial:
    command = server_command(
        args.server_bin, args.model, candidate, args.context_per_slot,
        getattr(args, "flash_attn", "auto"), getattr(args, "kv_unified", False),
    )
    # The repository launcher owns process startup and cleanup. Its explicit
    # flags prevent it from overriding the requested context or slot count.
    os.environ["LLAMA_SERVER_BIN"] = args.server_bin
    os.environ["LLAMA_MODEL_PATH"] = args.model
    try:
        with start_llama_server(host="127.0.0.1", extra_args=command[5:]) as server:
            with ProcessMemorySampler(server["process"].pid) as memory:
                for _ in range(args.warmup_requests):
                    warmup = stream_completion(
                        server["base_url"], TraceRequest("warmup", 0), time.monotonic(),
                        args.n_predict, args.timeout_s,
                    )
                    if warmup.error:
                        raise RuntimeError(f"warmup failed: {warmup.error}")
                trial = replay(
                    server["base_url"], trace, candidate, phase,
                    args.n_predict, args.timeout_s,
                )
            return dataclasses.replace(trial, peak_gpu_mib=memory.peak_mib)
    except (OSError, ValueError, RuntimeError) as exc:
        return Trial(
            candidate, phase, None, 0.0, None, len(trace), len(trace), 0.0, str(exc)
        )


def run_search(args: argparse.Namespace) -> dict:
    cache_types = parse_cache_types(args.cache_types)
    if "q8_0" in cache_types and args.flash_attn != "on":
        raise ValueError("set --flash-attn on when comparing q8_0 KV cache")
    grid = make_grid(
        parse_positive_ints(args.parallel),
        parse_positive_ints(args.batch_size),
        parse_positive_ints(args.ubatch_size),
        cache_types,
    )
    if not grid:
        raise ValueError("no valid candidates: ubatch-size must be <= batch-size")
    if args.context_per_slot < 1 or args.n_predict < 1 or args.trial_budget < 1:
        raise ValueError("context, n_predict, and trial budget must be positive")
    if args.ttft_limit_s <= 0 or args.memory_limit_mib <= 0:
        raise ValueError("TTFT and memory limits must be positive")
    if args.screen_requests < 1 or args.full_requests < args.screen_requests:
        raise ValueError("full request count must be >= screen request count")
    if (args.full_requests > 512 or args.finalists < 1
            or args.validation_repeats < 1 or args.warmup_requests < 0):
        raise ValueError(
            "full requests must be <= 512, finalists and validation repeats >= 1, "
            "and warmups >= 0"
        )
    if not Path(args.server_bin).is_file() or not Path(args.model).is_file():
        raise FileNotFoundError("supply an existing --server-bin and --model")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi is required to enforce the GPU memory limit")

    training = load_trace(Path(args.trace)) if args.trace else synthetic_trace(
        args.full_requests, args.seed, args.arrival_interval_s
    )
    heldout = load_trace(Path(args.validation_trace)) if args.validation_trace else synthetic_trace(
        args.full_requests, args.seed + 1, args.arrival_interval_s
    )
    stress = load_trace(Path(args.stress_trace)) if args.stress_trace else None
    heldout_shift = (
        load_trace(Path(args.shifted_validation_trace))
        if args.shifted_validation_trace else None
    )
    if len(training) < args.screen_requests:
        raise ValueError("training trace is shorter than --screen-requests")
    if any(len(trace) > 512 for trace in (training, heldout, stress, heldout_shift)
           if trace is not None):
        raise ValueError("each trace is limited to 512 requests")
    named_traces = [("train", training), ("heldout", heldout)]
    if stress is not None:
        named_traces.append(("stress", stress))
    if heldout_shift is not None:
        named_traces.append(("heldout_shift", heldout_shift))
    prompt_sets = [(name, {item.prompt for item in trace}) for name, trace in named_traces]
    for left in range(len(prompt_sets)):
        for right in range(left + 1, len(prompt_sets)):
            if prompt_sets[left][1] & prompt_sets[right][1]:
                raise ValueError(
                    f"{prompt_sets[left][0]} and {prompt_sets[right][0]} prompts must be disjoint"
                )

    screened: list[Trial] = []
    budget = len(grid) if args.strategy == "grid" else min(args.trial_budget, len(grid))
    for _ in range(budget):
        candidate = (
            grid[len(screened)] if args.strategy == "grid"
            else choose_next_candidate(grid, screened, args.ttft_limit_s, args.memory_limit_mib)
        )
        trace = training if args.strategy == "grid" else training[:args.screen_requests]
        trial = run_candidate(candidate, trace, "screen", args)
        screened.append(trial)
        if len(screened) == 1 and trial.error_message and "exited with code 127" in trial.error_message:
            raise RuntimeError(
                "llama-server exited with code 127 before serving requests; "
                "check that the CUDA module is loaded and required libraries are available"
            )
        print(
            f"{len(screened)}/{budget} {candidate} "
            f"p95={trial.p95_ttft_s} throughput={trial.throughput_tps:.2f} "
            f"memory={trial.peak_gpu_mib} errors={trial.errors}",
            file=sys.stderr, flush=True,
        )

    if all(trial.peak_gpu_mib is None for trial in screened):
        first_error = next((trial.error_message for trial in screened if trial.error_message), None)
        raise RuntimeError(
            "No GPU process memory samples were observed. "
            + (f"First trial error: {first_error}" if first_error else "Check NVML visibility.")
        )
    ranked = sorted(
        (trial for trial in screened if feasible(trial, args.ttft_limit_s, args.memory_limit_mib)),
        key=lambda trial: trial.throughput_tps,
        reverse=True,
    )
    candidates_for_confirmation = ranked
    if not candidates_for_confirmation and stress is None:
        candidates_for_confirmation = sorted(
            (trial for trial in screened if trial.errors == 0 and trial.peak_gpu_mib is not None),
            key=lambda trial: trial.p95_ttft_s or float("inf"),
        )
    # A second workload scenario is a selection constraint. The same TTFT and
    # memory limits must hold in both scenarios; held-out remains untouched.
    stress_screened = [
        run_candidate(trial.candidate, stress, "stress", args)
        for trial in candidates_for_confirmation
    ] if stress is not None else []
    if stress is not None:
        stress_feasible = {
            trial.candidate for trial in stress_screened
            if feasible(trial, args.ttft_limit_s, args.memory_limit_mib)
        }
        candidates_for_confirmation = [
            trial for trial in candidates_for_confirmation
            if trial.candidate in stress_feasible
        ]
    # Short screens are noisy. Full-length replays determine the final choice.
    finalists = candidates_for_confirmation[: args.finalists]
    confirmed = [
        run_candidate(trial.candidate, training, "confirm", args)
        for trial in finalists
    ]
    valid = [trial for trial in confirmed if feasible(trial, args.ttft_limit_s, args.memory_limit_mib)]
    winner = max(valid, key=lambda trial: trial.throughput_tps) if valid else None
    validations = [
        run_candidate(winner.candidate, heldout, f"heldout_{index + 1}", args)
        for index in range(args.validation_repeats)
    ] if winner else []
    shifted_validations = [
        run_candidate(winner.candidate, heldout_shift, f"heldout_shift_{index + 1}", args)
        for index in range(args.validation_repeats)
    ] if winner and heldout_shift is not None else []
    heldout_passes = [
        feasible(trial, args.ttft_limit_s, args.memory_limit_mib)
        for trial in validations
    ]
    shifted_passes = [
        feasible(trial, args.ttft_limit_s, args.memory_limit_mib)
        for trial in shifted_validations
    ]
    command = (
        shlex.join(server_command(
            args.server_bin, args.model, winner.candidate, args.context_per_slot,
            args.flash_attn, args.kv_unified,
        ))
        if winner else None
    )
    return {
        "strategy": args.strategy,
        "model": str(Path(args.model).resolve()),
        "server_bin": str(Path(args.server_bin).resolve()),
        "context_per_slot": args.context_per_slot,
        "cache_types": cache_types,
        "flash_attn": args.flash_attn,
        "kv_unified": args.kv_unified,
        "training_trace": args.trace or f"synthetic seed={args.seed}",
        "training_trace_sha256": trace_digest(training),
        "stress_trace": args.stress_trace,
        "stress_trace_sha256": trace_digest(stress) if stress is not None else None,
        "heldout_trace": args.validation_trace or f"synthetic seed={args.seed + 1}",
        "heldout_trace_sha256": trace_digest(heldout),
        "shifted_heldout_trace": args.shifted_validation_trace,
        "shifted_heldout_trace_sha256": (
            trace_digest(heldout_shift) if heldout_shift is not None else None
        ),
        "workload": {"n_predict": args.n_predict, "training_requests": len(training),
                     "heldout_requests": len(heldout),
                     "stress_requests": len(stress) if stress else None,
                     "shifted_heldout_requests": len(heldout_shift) if heldout_shift else None},
        "limits": {"p95_ttft_s": args.ttft_limit_s, "peak_gpu_mib": args.memory_limit_mib},
        "grid_size": len(grid),
        "candidates_tested": len(screened),
        "server_runs": (
            len(screened) + len(stress_screened) + len(confirmed)
            + len(validations) + len(shifted_validations)
        ),
        "screened": [dataclasses.asdict(trial) for trial in screened],
        "stress_screened": [dataclasses.asdict(trial) for trial in stress_screened],
        "confirmed": [dataclasses.asdict(trial) for trial in confirmed],
        "best_feasible_grid": (
            dataclasses.asdict(candidates_for_confirmation[0])
            if args.strategy == "grid" and ranked and candidates_for_confirmation else None
        ),
        "winner": dataclasses.asdict(winner) if winner else None,
        "heldout_replays": [dataclasses.asdict(trial) for trial in validations],
        "shifted_heldout_replays": [dataclasses.asdict(trial) for trial in shifted_validations],
        "heldout_feasible": all(heldout_passes) if validations else None,
        "shifted_heldout_feasible": all(shifted_passes) if shifted_validations else None,
        "heldout_violation_rate": (
            1.0 - sum(heldout_passes) / len(heldout_passes) if validations else None
        ),
        "heldout_throughput_mean_tps": (
            statistics.mean(trial.throughput_tps for trial in validations)
            if validations else None
        ),
        "heldout_throughput_stdev_tps": (
            statistics.stdev(trial.throughput_tps for trial in validations)
            if len(validations) > 1 else None
        ),
        "shifted_heldout_throughput_mean_tps": (
            statistics.mean(trial.throughput_tps for trial in shifted_validations)
            if shifted_validations else None
        ),
        "shifted_heldout_throughput_stdev_tps": (
            statistics.stdev(trial.throughput_tps for trial in shifted_validations)
            if len(shifted_validations) > 1 else None
        ),
        "server_command": command,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", required=True, help="path to llama-server")
    parser.add_argument("--model", required=True, help="path to a GGUF model")
    parser.add_argument("--ttft-limit-s", type=float, required=True)
    parser.add_argument("--memory-limit-mib", type=float, required=True)
    parser.add_argument("--context-per-slot", type=int, default=2048)
    parser.add_argument("--parallel", default="1,2,4,8")
    parser.add_argument("--batch-size", default="512,1024,2048")
    parser.add_argument("--ubatch-size", default="256,512")
    parser.add_argument("--cache-types", default="f16", help="f16, q8_0, or both")
    parser.add_argument("--flash-attn", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--kv-unified", action="store_true",
                        help="use llama-server's unified KV pool, as in auto-parallel mode")
    parser.add_argument("--strategy", choices=("bounded", "grid"), default="bounded")
    parser.add_argument("--trial-budget", type=int, default=12)
    parser.add_argument("--screen-requests", type=int, default=50)
    parser.add_argument("--full-requests", type=int, default=100)
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--validation-repeats", type=int, default=3)
    parser.add_argument("--n-predict", type=int, default=32)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--arrival-interval-s", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=592)
    parser.add_argument("--trace", help="training JSONL with prompt and arrival_s")
    parser.add_argument("--stress-trace", help="second training scenario; must also meet the limits")
    parser.add_argument("--validation-trace", help="held-out JSONL with prompt and arrival_s")
    parser.add_argument("--shifted-validation-trace", help="held-out shifted workload JSONL")
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--output", default="results/slo_selector.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        report = run_search(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["server_command"]:
        print(report["server_command"])
    else:
        print("No feasible configuration found among the tested candidates.")
    print(f"Report: {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
