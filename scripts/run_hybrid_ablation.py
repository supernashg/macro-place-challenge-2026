#!/usr/bin/env python3
"""
Run ablations for the GNN + GPU hybrid placer and write a markdown report.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, List

from macro_place.evaluate import evaluate_benchmark


LOGGER = logging.getLogger("run_hybrid_ablation")

DEFAULT_BENCHMARKS = ["ibm01", "ibm06", "ibm12", "ibm18"]
DEFAULT_PLACERS = [
    "submissions/examples/simple_random_placer.py",
    "submissions/examples/greedy_row_placer.py",
    "submissions/examples/gnn_gpu_hybrid_placer.py",
]


def _load_placer(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path.resolve()))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load placer from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in vars(mod).values():
        if isinstance(attr, type) and callable(getattr(attr, "place", None)):
            return attr()
    raise RuntimeError(f"No placer class with place() found in {path}")


def _aggregate(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["placer"]), []).append(row)

    summary: Dict[str, Dict[str, float]] = {}
    for placer_name, entries in grouped.items():
        summary[placer_name] = {
            "avg_proxy": mean(float(e["proxy"]) for e in entries),
            "avg_runtime_sec": mean(float(e["runtime"]) for e in entries),
            "total_overlaps": float(sum(int(e["overlaps"]) for e in entries)),
        }
    return summary


def _write_report(
    report_path: Path,
    rows: List[Dict[str, object]],
    summary: Dict[str, Dict[str, float]],
    benchmarks: List[str],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines = [
        "# Hybrid Placer Ablation Report",
        "",
        f"- Generated at (UTC): `{generated_at}`",
        f"- Benchmarks: `{', '.join(benchmarks)}`",
        "",
        "## Summary",
        "",
        "| Placer | Avg Proxy | Avg Runtime (s) | Total Overlaps |",
        "|---|---:|---:|---:|",
    ]
    for placer_name, metrics in summary.items():
        lines.append(
            f"| {placer_name} | {metrics['avg_proxy']:.4f} | "
            f"{metrics['avg_runtime_sec']:.2f} | {int(metrics['total_overlaps'])} |"
        )

    lines.extend(
        [
            "",
            "## Per-Benchmark Results",
            "",
            "| Benchmark | Placer | Proxy | WL | Density | Congestion | Overlaps | Runtime (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['benchmark']} | {row['placer']} | {row['proxy']:.4f} | "
            f"{row['wirelength']:.4f} | {row['density']:.4f} | {row['congestion']:.4f} | "
            f"{row['overlaps']} | {row['runtime']:.2f} |"
        )

    report_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and report hybrid placer ablations.")
    parser.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    parser.add_argument("--placers", nargs="+", default=DEFAULT_PLACERS)
    parser.add_argument(
        "--testcase-root",
        default="external/MacroPlacement/Testcases/ICCAD04",
        help="ICCAD04 benchmark root.",
    )
    parser.add_argument(
        "--report-path",
        default="outputs/results/hybrid_ablation_report.md",
        help="Where to write markdown report.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    rows: List[Dict[str, object]] = []
    for placer_path in args.placers:
        placer_file = Path(placer_path)
        placer = _load_placer(placer_file)
        placer_name = type(placer).__name__
        LOGGER.info("Running ablation for placer=%s", placer_name)
        for benchmark_name in args.benchmarks:
            result = evaluate_benchmark(
                placer=placer,
                name=benchmark_name,
                testcase_root=args.testcase_root,
            )
            rows.append(
                {
                    "benchmark": benchmark_name,
                    "placer": placer_name,
                    "proxy": float(result["proxy_cost"]),
                    "wirelength": float(result["wirelength"]),
                    "density": float(result["density"]),
                    "congestion": float(result["congestion"]),
                    "overlaps": int(result["overlaps"]),
                    "runtime": float(result["runtime"]),
                }
            )

    summary = _aggregate(rows)
    report_path = Path(args.report_path)
    _write_report(report_path, rows, summary, args.benchmarks)
    LOGGER.info("Wrote ablation report to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
