#!/usr/bin/env python3
"""Compare a bounded SLO search with its exhaustive-grid reference."""

import argparse
import json
from pathlib import Path


def compare(bounded: dict, grid: dict) -> dict:
    if bounded.get("strategy") != "bounded" or grid.get("strategy") != "grid":
        raise ValueError("provide a bounded report followed by a grid report")
    for key in ("model", "server_bin", "context_per_slot", "training_trace", "limits", "grid_size"):
        if bounded.get(key) != grid.get(key):
            raise ValueError(f"reports differ in {key}; compare runs with the same setup")
    for key in (
        "training_trace_sha256", "stress_trace_sha256", "heldout_trace_sha256",
        "shifted_heldout_trace_sha256", "workload", "stress_trace",
        "shifted_heldout_trace", "cache_types", "flash_attn", "kv_unified",
    ):
        if key in bounded or key in grid:
            if bounded.get(key) != grid.get(key):
                raise ValueError(f"reports differ in {key}; compare runs with the same setup")
    oracle = grid.get("best_feasible_grid")
    if oracle is None:
        return {"oracle_feasible": False, "throughput_fraction": None}
    winner = bounded.get("winner")
    fraction = (
        winner["throughput_tps"] / oracle["throughput_tps"]
        if winner and oracle["throughput_tps"] > 0 else 0.0
    )
    bounded_heldout = bounded.get("heldout_throughput_mean_tps")
    grid_heldout = grid.get("heldout_throughput_mean_tps")
    return {
        "oracle_feasible": True,
        "bounded_feasible": winner is not None,
        "throughput_fraction": fraction,
        "throughput_fraction_basis": "bounded confirmed replay / best feasible grid screening replay",
        "bounded_confirmed_tps": winner["throughput_tps"] if winner else None,
        "grid_best_screen_tps": oracle["throughput_tps"],
        "grid_confirmed_tps": (
            grid["winner"]["throughput_tps"] if grid.get("winner") else None
        ),
        "heldout_throughput_fraction": (
            bounded_heldout / grid_heldout
            if bounded_heldout is not None and grid_heldout and grid_heldout > 0
            else None
        ),
        "bounded_trials": bounded["candidates_tested"],
        "grid_trials": grid["candidates_tested"],
        "bounded_server_runs": sum(
            len(bounded.get(key, []))
            for key in ("screened", "stress_screened", "confirmed", "heldout_replays",
                        "shifted_heldout_replays")
        ),
        "grid_server_runs": sum(
            len(grid.get(key, []))
            for key in ("screened", "stress_screened", "confirmed", "heldout_replays",
                        "shifted_heldout_replays")
        ),
        "heldout_slo_met": bounded.get("heldout_feasible"),
        "shifted_heldout_slo_met": bounded.get("shifted_heldout_feasible"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounded_report", type=Path)
    parser.add_argument("grid_report", type=Path)
    args = parser.parse_args()
    bounded = json.loads(args.bounded_report.read_text(encoding="utf-8"))
    grid = json.loads(args.grid_report.read_text(encoding="utf-8"))
    try:
        result = compare(bounded, grid)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
