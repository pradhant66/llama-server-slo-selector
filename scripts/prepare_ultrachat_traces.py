#!/usr/bin/env python3
"""Build disjoint llama-server traces from public UltraChat 200k prompts.

The Hugging Face dataset viewer serves up to 100 rows per request. Sampling
random pages across the full train split avoids taking only the first rows.
Arrivals are synthetic; prompt text and its length distribution are from the
dataset. The generated manifest records the source rows and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = "HuggingFaceH4/ultrachat_200k"
API = "https://datasets-server.huggingface.co/rows"


def fetch_page(offset: int, length: int = 100) -> dict:
    query = urllib.parse.urlencode({
        "dataset": DATASET, "config": "default", "split": "train_sft",
        "offset": offset, "length": length,
    })
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=30) as response:
                return json.load(response)
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"dataset page offset {offset} failed: {last_error}")


def collect_prompts(page_fetcher, page_count: int, seed: int) -> list[dict]:
    if page_count < 1:
        raise ValueError("page count must be positive")
    first = page_fetcher(0)
    total = int(first["num_rows_total"])
    pages = math.ceil(total / 100)
    rng = random.Random(seed)
    chosen = [0] + rng.sample(range(1, pages), min(page_count - 1, pages - 1))
    prompts = {}
    for page_number in chosen:
        page = first if page_number == 0 else page_fetcher(page_number * 100)
        for item in page["rows"]:
            if "prompt" in item.get("truncated_cells", []):
                continue
            prompt = item.get("row", {}).get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            prompt = prompt.strip()
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            prompts.setdefault(digest, {
                "prompt": prompt,
                "source_row_idx": int(item["row_idx"]),
                "words": len(prompt.split()),
                "sha256": digest,
            })
    return list(prompts.values())


def make_traces(
    prompts: list[dict], count: int, seed: int, short_range: tuple[int, int],
    long_range: tuple[int, int], train_long: float, stress_long: float,
    heldout_long: float, heldout_shift_long: float,
    arrival_interval_s: float, stress_arrival_interval_s: float,
) -> dict[str, list[dict]]:
    if count < 1 or any(not 0 <= value <= 1 for value in (
        train_long, stress_long, heldout_long, heldout_shift_long
    )):
        raise ValueError("count must be positive and long fractions must be between 0 and 1")
    if arrival_interval_s < 0 or stress_arrival_interval_s < 0:
        raise ValueError("arrival intervals must be nonnegative")
    rng = random.Random(seed)
    short = [item for item in prompts if short_range[0] <= item["words"] <= short_range[1]]
    long = [item for item in prompts if long_range[0] <= item["words"] <= long_range[1]]
    rng.shuffle(short)
    rng.shuffle(long)
    traces = {}
    for name, fraction, interval in (
        ("train", train_long, arrival_interval_s),
        ("stress", stress_long, stress_arrival_interval_s),
        ("heldout", heldout_long, arrival_interval_s),
        ("heldout_shift", heldout_shift_long, stress_arrival_interval_s),
    ):
        n_long = round(count * fraction)
        n_short = count - n_long
        if len(short) < n_short or len(long) < n_long:
            raise ValueError(
                f"insufficient prompts for {name}: need {n_short} short and {n_long} long, "
                f"have {len(short)} short and {len(long)} long; increase --pages or widen bands"
            )
        selected = [short.pop() for _ in range(n_short)] + [long.pop() for _ in range(n_long)]
        rng.shuffle(selected)
        traces[name] = [
            {**item, "arrival_s": round(index * interval, 6)}
            for index, item in enumerate(selected)
        ]
    return traces


def write_traces(output_dir: Path, traces: dict[str, list[dict]], metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, items in traces.items():
        path = output_dir / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
            encoding="utf-8",
        )
    manifest = {
        **metadata,
        "traces": {
            name: {
                "requests": len(items),
                "mean_words": sum(item["words"] for item in items) / len(items),
                "source_row_indices": [item["source_row_idx"] for item in items],
                "prompt_sha256": [item["sha256"] for item in items],
            }
            for name, items in traces.items()
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def parse_range(raw: str) -> tuple[int, int]:
    values = raw.split(":")
    if len(values) != 2:
        raise ValueError("word range must be MIN:MAX")
    low, high = map(int, values)
    if low < 1 or high < low:
        raise ValueError("word range must have 1 <= MIN <= MAX")
    return low, high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ultrachat-traces"))
    parser.add_argument("--pages", type=int, default=50, help="up to 100 sampled rows per page")
    parser.add_argument("--requests", type=int, default=60, help="requests per trace")
    parser.add_argument("--seed", type=int, default=592)
    parser.add_argument("--short-words", default="20:180")
    parser.add_argument("--long-words", default="250:900")
    parser.add_argument("--train-long-fraction", type=float, default=0.30)
    parser.add_argument("--stress-long-fraction", type=float, default=0.60)
    parser.add_argument("--heldout-long-fraction", type=float, default=0.30)
    parser.add_argument("--heldout-shift-long-fraction", type=float, default=0.60)
    parser.add_argument("--arrival-interval-s", type=float, default=0.05)
    parser.add_argument("--stress-arrival-interval-s", type=float, default=0.05)
    args = parser.parse_args()
    short_range = parse_range(args.short_words)
    long_range = parse_range(args.long_words)
    if short_range[1] >= long_range[0]:
        parser.error("short and long word bands must not overlap")
    prompts = collect_prompts(fetch_page, args.pages, args.seed)
    traces = make_traces(
        prompts, args.requests, args.seed, short_range, long_range,
        args.train_long_fraction, args.stress_long_fraction,
        args.heldout_long_fraction, args.heldout_shift_long_fraction,
        args.arrival_interval_s,
        args.stress_arrival_interval_s,
    )
    write_traces(args.output_dir, traces, {
        "dataset": DATASET,
        "config": "default",
        "split": "train_sft",
        "seed": args.seed,
        "sampled_pages": args.pages,
        "short_words": short_range,
        "long_words": long_range,
        "long_fractions": {
            "train": args.train_long_fraction,
            "stress": args.stress_long_fraction,
            "heldout": args.heldout_long_fraction,
            "heldout_shift": args.heldout_shift_long_fraction,
        },
        "arrival_interval_s": args.arrival_interval_s,
        "stress_arrival_interval_s": args.stress_arrival_interval_s,
    })
    for name, items in traces.items():
        print(f"{name}: {len(items)} requests, mean {sum(i['words'] for i in items)/len(items):.1f} words")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
