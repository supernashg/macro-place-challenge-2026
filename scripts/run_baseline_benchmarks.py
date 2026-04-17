#!/usr/bin/env python3
"""
Run reproducible baseline benchmark sweeps and persist results.

This script is intentionally lightweight and uses the existing evaluation
pipeline (`macro_place.evaluate.evaluate_benchmark`) for consistency.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List

import torch

from macro_place.evaluate import evaluate_benchmark


LOGGER = logging.getLogger("baseline_runner")

DEFAULT_BENCHMARKS = ["ibm01", "ibm06", "ibm12", "ibm18"]
DEFAULT_PLACERS = [
    "submissions/examples/simple_random_placer.py",
    "submissions/examples/greedy_row_placer.py",
]


def _load_placer(path: Path):
    """Load a placer class instance from a python source file."""
    import importlib.util

    path = path.resolve()
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load placer from {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for attr in vars(module).values():
        if (
            isinstance(attr, type)
            and attr.__module__ == path.stem
            and callable(getattr(attr, "place", None))
        ):
            return attr()
    raise RuntimeError(f"No placer class with place() found in {path}")


def _ensure_output_dirs() -> Path:
    out_dir = Path("outputs") / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compact_result(result: Dict[str, object], placer_name: str, seed: int) -> Dict[str, object]:
    return {
        "benchmark": result["name"],
        "placer": placer_name,
        "seed": seed,
        "proxy_cost": float(result["proxy_cost"]),
        "wirelength": float(result["wirelength"]),
        "density": float(result["density"]),
        "congestion": float(result["congestion"]),
        "overlaps": int(result["overlaps"]),
        "runtime_sec": float(result["runtime"]),
        "valid": bool(result["valid"]),
        "sa_baseline": result["sa_baseline"],
        "replace_baseline": result["replace_baseline"],
    }


def _summarize(rows: Iterable[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["placer"]), []).append(row)

    summary: Dict[str, Dict[str, float]] = {}
    for placer, entries in grouped.items():
        summary[placer] = {
            "mean_proxy_cost": mean(float(e["proxy_cost"]) for e in entries),
            "mean_runtime_sec": mean(float(e["runtime_sec"]) for e in entries),
            "total_overlaps": float(sum(int(e["overlaps"]) for e in entries)),
            "valid_ratio": mean(1.0 if bool(e["valid"]) else 0.0 for e in entries),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible baseline benchmark sweeps.")
    parser.add_argument(
        "--placers",
        nargs="+",
        default=DEFAULT_PLACERS,
        help="Placer Python files to evaluate.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=DEFAULT_BENCHMARKS,
        help="Benchmark names under external/MacroPlacement/Testcases/ICCAD04.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for deterministic runs.",
    )
    parser.add_argument(
        "--testcase-root",
        default="external/MacroPlacement/Testcases/ICCAD04",
        help="ICCAD04 root directory.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    out_dir = _ensure_output_dirs()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"baseline_metrics_{ts}.json"
    csv_path = out_dir / f"baseline_metrics_{ts}.csv"

    _seed_everything(args.seed)
    all_rows: List[Dict[str, object]] = []

    for placer_file in args.placers:
        placer_path = Path(placer_file)
        placer = _load_placer(placer_path)
        placer_name = type(placer).__name__
        LOGGER.info("Evaluating placer=%s from %s", placer_name, placer_path)

        for benchmark_name in args.benchmarks:
            result = evaluate_benchmark(
                placer=placer,
                name=benchmark_name,
                testcase_root=args.testcase_root,
            )
            row = _compact_result(result, placer_name=placer_name, seed=args.seed)
            all_rows.append(row)
            LOGGER.info(
                "benchmark=%s proxy=%.4f overlaps=%d runtime=%.2fs valid=%s",
                benchmark_name,
                row["proxy_cost"],
                row["overlaps"],
                row["runtime_sec"],
                row["valid"],
            )

    payload = {
        "generated_at_utc": ts,
        "seed": args.seed,
        "benchmarks": args.benchmarks,
        "placers": args.placers,
        "results": all_rows,
        "summary": _summarize(all_rows),
    }
    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "benchmark",
                "placer",
                "seed",
                "proxy_cost",
                "wirelength",
                "density",
                "congestion",
                "overlaps",
                "runtime_sec",
                "valid",
                "sa_baseline",
                "replace_baseline",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    LOGGER.info("Wrote JSON metrics to %s", json_path)
    LOGGER.info("Wrote CSV metrics to %s", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
