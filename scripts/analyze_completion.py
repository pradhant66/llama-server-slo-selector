#!/usr/bin/env python3
"""Validate and summarize the copied Scholar completion comparisons."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "dyno-server",
    "throughput-only",
    "no-stress",
    "stress-aware",
    "ttft4/no-stress",
    "ttft4/stress-aware",
)
TRACE_KEYS = (
    "training_trace_sha256",
    "heldout_trace_sha256",
    "shifted_heldout_trace_sha256",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_summary(replays: list[dict]) -> Optional[dict]:
    if not replays:
        return None
    return {
        "replays": len(replays),
        "mean_throughput_tps": statistics.mean(t["throughput_tps"] for t in replays),
        "p95_ttft_s": [t["p95_ttft_s"] for t in replays],
        "max_p95_ttft_s": max(t["p95_ttft_s"] for t in replays),
        "max_peak_gpu_mib": max(t["peak_gpu_mib"] for t in replays),
        "errors": sum(t["errors"] for t in replays),
    }


def summarize(raw: Path) -> dict:
    grid = load(raw / "ultrachat-kv-grid.json")
    reports = {name: load(raw / "completion" / f"{name}.json") for name in NAMES}
    for name, report in reports.items():
        for key in TRACE_KEYS:
            if report[key] != grid[key]:
                raise ValueError(f"{name} has a different {key}")
        expected_limit = 4.0 if name.startswith("ttft4/") else 6.5
        if report["limits"] != {"p95_ttft_s": expected_limit,
                                 "peak_gpu_mib": 5300.0}:
            raise ValueError(f"{name} has unexpected limits")
        if "stress-aware" in name and report["stress_trace_sha256"] != grid["stress_trace_sha256"]:
            raise ValueError(f"{name} has a different stress trace")
        if "no-stress" in name and report["stress_trace_sha256"] is not None:
            raise ValueError(f"{name} unexpectedly used a stress trace")

    summary = {}
    for name, report in reports.items():
        winner = report.get("winner")
        summary[name] = {
            "limits": report["limits"],
            "winner": winner["candidate"] if winner else None,
            "train_or_confirm": {
                key: (winner or report.get("train") or {}).get(key)
                for key in ("p95_ttft_s", "throughput_tps", "peak_gpu_mib", "errors")
            } if winner or report.get("train") else None,
            "train_feasible": report.get("train_feasible"),
            "candidates_screened": report.get("candidates_tested"),
            "stress_trials": len(report.get("stress_screened", [])),
            "server_runs": report["server_runs"],
            "normal_heldout_feasible": report["heldout_feasible"],
            "shifted_heldout_feasible": report["shifted_heldout_feasible"],
            "normal_heldout": replay_summary(report["heldout_replays"]),
            "shifted_heldout": replay_summary(report["shifted_heldout_replays"]),
        }

    if summary["no-stress"]["winner"] != summary["stress-aware"]["winner"]:
        raise ValueError("6.5-second paired runs did not select the same command")
    if summary["ttft4/stress-aware"]["winner"] is not None:
        raise ValueError("4.0-second stress-aware run unexpectedly found a winner")
    dyno = reports["dyno-server"]
    expected_options = {
        "--batch-size=4096", "--ubatch-size=512", "--cache-type-k=f16",
        "--cache-type-v=f16", "--flash-attn=on",
    }
    if set(dyno["server_options"]) != expected_options:
        raise ValueError("Dyno server flags do not match the inspected thorough report")
    if dyno["resolved_server_props"]["total_slots"] != 4:
        raise ValueError("Dyno's resolved slot count changed")
    selected_normal = summary["stress-aware"]["normal_heldout"]["mean_throughput_tps"]
    dyno_normal = summary["dyno-server"]["normal_heldout"]["mean_throughput_tps"]
    selected_shifted = summary["stress-aware"]["shifted_heldout"]["mean_throughput_tps"]
    dyno_shifted = summary["dyno-server"]["shifted_heldout"]["mean_throughput_tps"]
    summary["comparisons"] = {
        "throughput_only_memory_over_cap_mib": (
            summary["throughput-only"]["train_or_confirm"]["peak_gpu_mib"] - 5300.0
        ),
        "stress_aware_same_winner_at_6_5_s": True,
        "normal_only_fails_shifted_heldout_at_4_s": (
            summary["ttft4/no-stress"]["normal_heldout_feasible"] is True
            and summary["ttft4/no-stress"]["shifted_heldout_feasible"] is False
        ),
        "stress_aware_reports_no_winner_at_4_s": True,
        "selected_vs_dyno_normal_throughput_gain_pct": 100 * (selected_normal / dyno_normal - 1),
        "selected_vs_dyno_shifted_throughput_gain_pct": 100 * (selected_shifted / dyno_shifted - 1),
    }
    return summary


def main() -> None:
    summary = summarize(ROOT / "results-scholar")
    output = ROOT / "analysis/completion_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in NAMES:
        item = summary[name]
        print(f"{name}: winner={item['winner']}, runs={item['server_runs']}, "
              f"normal={item['normal_heldout_feasible']}, "
              f"shifted={item['shifted_heldout_feasible']}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
