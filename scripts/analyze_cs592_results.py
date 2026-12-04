#!/usr/bin/env python3
"""Rebuild CS592 result tables and figures from the copied Scholar reports.

Run from the repository root with `python3 scripts/analyze_cs592_results.py`.
Figures require matplotlib; the JSON and CSV summaries use only Python's
standard library. No GPU or network connection is needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ("default-a", "selected-a", "selected-b", "default-b")
WORKLOADS = ("heldout_replays", "shifted_heldout_replays")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_values(manifest: dict, key: str) -> set:
    return {
        value
        for trace in manifest["traces"].values()
        for value in trace[key]
    }


def ppl(path: Path) -> float:
    matches = re.findall(r"Final estimate: PPL = ([0-9.]+)", path.read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise ValueError(f"expected one final perplexity estimate in {path}")
    return float(matches[0])


def feasible(trial: dict, ttft_limit: float, memory_limit: float) -> bool:
    return (
        trial["errors"] == 0
        and trial["p95_ttft_s"] is not None
        and trial["peak_gpu_mib"] is not None
        and trial["p95_ttft_s"] <= ttft_limit
        and trial["peak_gpu_mib"] <= memory_limit
    )


def summarize(raw: Path) -> tuple[dict, list[dict]]:
    old_manifest = read_json(raw / "ultrachat-traces/manifest.json")
    final_manifest = read_json(raw / "ultrachat-final-traces/manifest.json")
    overlaps = {
        key: len(manifest_values(old_manifest, key) & manifest_values(final_manifest, key))
        for key in ("source_row_indices", "prompt_sha256")
    }
    if any(overlaps.values()):
        raise ValueError(f"final traces overlap development traces: {overlaps}")

    reports = {name: read_json(raw / "final-paired" / f"{name}.json") for name in RUNS}
    grid = read_json(raw / "ultrachat-kv-grid.json")
    bounded = read_json(raw / "ultrachat-kv-bounded.json")
    limits = grid["limits"]
    if bounded["limits"] != limits:
        raise ValueError("bounded and grid reports have different limits")
    if any(report["limits"] != limits for report in reports.values()):
        raise ValueError("final reports have different limits from the search")
    for key in ("training_trace_sha256", "heldout_trace_sha256", "shifted_heldout_trace_sha256"):
        if len({report[key] for report in reports.values()}) != 1:
            raise ValueError(f"final reports have mismatched {key}")
    if not all(
        report["train_feasible"] and report["heldout_feasible"]
        and report["shifted_heldout_feasible"]
        for report in reports.values()
    ):
        raise ValueError("at least one final replay violates a declared limit")

    rows = []
    final = {}
    for workload in WORKLOADS:
        label = "normal" if workload == "heldout_replays" else "shifted"
        final[label] = {}
        for configuration in ("default", "selected"):
            trials = [
                trial
                for name, report in reports.items()
                if name.startswith(configuration)
                for trial in report[workload]
            ]
            if len(trials) != 6:
                raise ValueError(f"expected six {configuration} {label} replays")
            final[label][configuration] = {
                "throughput_mean_tps": statistics.mean(t["throughput_tps"] for t in trials),
                "throughput_sample_sd_tps": statistics.stdev(t["throughput_tps"] for t in trials),
                "p95_ttft_mean_s": statistics.mean(t["p95_ttft_s"] for t in trials),
                "p95_ttft_max_s": max(t["p95_ttft_s"] for t in trials),
                "peak_gpu_max_mib": max(t["peak_gpu_mib"] for t in trials),
                "errors": sum(t["errors"] for t in trials),
                "replays": len(trials),
            }
        default = final[label]["default"]["throughput_mean_tps"]
        selected = final[label]["selected"]["throughput_mean_tps"]
        final[label]["throughput_gain_pct"] = 100 * (selected / default - 1)

        for name, report in reports.items():
            for index, trial in enumerate(report[workload], 1):
                rows.append({
                    "run": name, "configuration": name.split("-")[0],
                    "workload": label, "repeat": index,
                    "throughput_tps": trial["throughput_tps"],
                    "p95_ttft_s": trial["p95_ttft_s"],
                    "peak_gpu_mib": trial["peak_gpu_mib"],
                    "errors": trial["errors"],
                })

    ttft_limit = limits["p95_ttft_s"]
    memory_limit = limits["peak_gpu_mib"]
    valid = [t for t in grid["screened"] if feasible(t, ttft_limit, memory_limit)]
    throughput_only = max(grid["screened"], key=lambda t: t["throughput_tps"])
    best_feasible = max(valid, key=lambda t: t["throughput_tps"])
    stress_by_candidate = {
        tuple(sorted(trial["candidate"].items())): trial
        for trial in grid["stress_screened"]
    }
    sensitivity = []
    for limit in (3.0, 4.0, 4.5, 5.0, 6.5):
        normal_feasible = [
            trial for trial in grid["screened"]
            if feasible(trial, limit, memory_limit)
        ]
        both_feasible = [
            trial for trial in normal_feasible
            if (stress := stress_by_candidate.get(tuple(sorted(trial["candidate"].items()))))
            and feasible(stress, limit, memory_limit)
        ]
        normal_best = max(normal_feasible, key=lambda t: t["throughput_tps"], default=None)
        both_best = max(both_feasible, key=lambda t: t["throughput_tps"], default=None)
        normal_best_stress = (
            stress_by_candidate.get(tuple(sorted(normal_best["candidate"].items())))
            if normal_best else None
        )
        sensitivity.append({
            "ttft_limit_s": limit,
            "normal_feasible_candidates": len(normal_feasible),
            "normal_and_stress_feasible_candidates": len(both_feasible),
            "normal_only_best": normal_best["candidate"] if normal_best else None,
            "normal_only_best_stress_p95_s": (
                normal_best_stress["p95_ttft_s"] if normal_best_stress else None
            ),
            "normal_and_stress_best": both_best["candidate"] if both_best else None,
        })
    quality = {cache: ppl(raw / f"quality-full-{cache}.log") for cache in ("f16", "q8_0")}
    quality["q8_increase_pct"] = 100 * (quality["q8_0"] / quality["f16"] - 1)
    summary = {
        "data_location": str(raw),
        "limits": limits,
        "final_trace_overlaps": overlaps,
        "final_trace_hashes": {
            key: next(iter({report[key] for report in reports.values()}))
            for key in ("training_trace_sha256", "heldout_trace_sha256", "shifted_heldout_trace_sha256")
        },
        "final": final,
        "search": {
            "bounded_candidates": bounded["candidates_tested"],
            "grid_candidates": grid["candidates_tested"],
            "bounded_server_runs": bounded["server_runs"],
            "grid_server_runs": grid["server_runs"],
            "bounded_heldout_mean_tps": bounded["heldout_throughput_mean_tps"],
            "grid_heldout_mean_tps": grid["heldout_throughput_mean_tps"],
            "bounded_grid_heldout_fraction": (
                bounded["heldout_throughput_mean_tps"] / grid["heldout_throughput_mean_tps"]
            ),
            "throughput_only_screen": throughput_only,
            "best_feasible_screen": best_feasible,
            "slo_sensitivity_from_grid_screens": sensitivity,
        },
        "quality_ppl": quality,
        "environment": (raw / "final-paired/environment.txt").read_text(encoding="utf-8"),
    }
    return summary, rows


def write_figures(summary: dict, output: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; wrote JSON and CSV without figures")
        return

    colors = {"default": "#58799c", "selected": "#dc7648"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, metric, ylabel in (
        (axes[0], "throughput_mean_tps", "Output throughput (tokens/s)"),
        (axes[1], "p95_ttft_mean_s", "Mean of replay P95 TTFT (s)"),
    ):
        for position, workload in enumerate(("normal", "shifted")):
            for offset, configuration in ((-0.19, "default"), (0.19, "selected")):
                item = summary["final"][workload][configuration]
                axis.bar(position + offset, item[metric], 0.36,
                         color=colors[configuration], label=configuration if position == 0 else None)
        axis.set_xticks([0, 1], ["Normal", "Longer prompts"])
        axis.set_ylabel(ylabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    limit = summary["limits"]["p95_ttft_s"]
    axes[1].axhline(limit, ls="--", lw=1, color="#555555")
    axes[1].set_ylim(0, limit + 0.8)
    axes[1].text(0.98, limit + 0.1, f"{limit:g} s limit", ha="right", va="bottom",
                 fontsize=9)
    axes[0].legend(frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"final_comparison.{extension}", dpi=220)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.5, 3.7), layout="constrained")
    search = summary["search"]
    bars = axis.bar([0, 1], [search["bounded_server_runs"], search["grid_server_runs"]],
                    width=0.55, color=[colors["selected"], colors["default"]])
    axis.bar_label(bars, padding=4)
    axis.set_xticks([0, 1], ["Bounded search", "Full grid"])
    axis.set_ylabel("Total server runs")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"search_cost.{extension}", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "results-scholar")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, rows = summarize(args.raw)
    (args.output_dir / "results_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "final_replays.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "slo_sensitivity.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ("ttft_limit_s", "normal_feasible_candidates",
                  "normal_and_stress_feasible_candidates", "normal_only_best_stress_p95_s",
                  "normal_only_best", "normal_and_stress_best")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in summary["search"]["slo_sensitivity_from_grid_screens"]:
            writer.writerow(item)
    write_figures(summary, args.output_dir)
    print(f"Wrote results to {args.output_dir}")
    for name, result in summary["final"].items():
        print(f"{name}: {result['throughput_gain_pct']:.4f}% throughput gain")


if __name__ == "__main__":
    main()
