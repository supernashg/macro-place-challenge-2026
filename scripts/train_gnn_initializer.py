#!/usr/bin/env python3
"""
Train a lightweight GNN initializer with benchmark-wise validation split.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

from macro_place.benchmark import Benchmark
from macro_place.gnn_initializer import GNNInitializer, GNNInitializerConfig
from macro_place.graph_features import split_benchmarks_by_name
from macro_place.loader import load_benchmark_from_dir


LOGGER = logging.getLogger("train_gnn_initializer")

IBM_BENCHMARKS = [
    "ibm01",
    "ibm02",
    "ibm03",
    "ibm04",
    "ibm06",
    "ibm07",
    "ibm08",
    "ibm09",
    "ibm10",
    "ibm11",
    "ibm12",
    "ibm13",
    "ibm14",
    "ibm15",
    "ibm16",
    "ibm17",
    "ibm18",
]


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_greedy_targets(benchmark: Benchmark) -> torch.Tensor:
    import importlib.util

    placer_file = Path("submissions/examples/greedy_row_placer.py").resolve()
    spec = importlib.util.spec_from_file_location(placer_file.stem, str(placer_file))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load greedy_row_placer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    placer = mod.GreedyRowPlacer()
    return placer.place(benchmark)


def _build_samples(
    benchmark_names: Sequence[str],
    testcase_root: Path,
    target_mode: str,
) -> List[Tuple[Benchmark, torch.Tensor]]:
    samples: List[Tuple[Benchmark, torch.Tensor]] = []
    for name in benchmark_names:
        benchmark, _ = load_benchmark_from_dir(str(testcase_root / name))
        if target_mode == "greedy":
            target = _load_greedy_targets(benchmark)
        else:
            target = benchmark.macro_positions.clone()
        samples.append((benchmark, target))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Train GNN initializer for macro placement.")
    parser.add_argument(
        "--testcase-root",
        default="external/MacroPlacement/Testcases/ICCAD04",
        help="Directory containing IBM benchmark folders.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=IBM_BENCHMARKS,
        help="Benchmark names to include for training.",
    )
    parser.add_argument(
        "--val-count",
        type=int,
        default=4,
        help="Number of benchmarks reserved for validation.",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-mode",
        choices=["initial", "greedy"],
        default="greedy",
        help="Supervision targets: initial placement or greedy-row pseudo labels.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/models/gnn_initializer.pt",
        help="Where to save model checkpoint.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    _seed_all(args.seed)

    testcase_root = Path(args.testcase_root)
    if not testcase_root.exists():
        raise FileNotFoundError(f"Missing benchmark root: {testcase_root}")

    train_names, val_names = split_benchmarks_by_name(args.benchmarks, val_count=args.val_count)
    LOGGER.info("Train benchmarks: %s", train_names)
    LOGGER.info("Val benchmarks: %s", val_names)

    train_samples = _build_samples(train_names, testcase_root, target_mode=args.target_mode)
    val_samples = _build_samples(val_names, testcase_root, target_mode=args.target_mode) if val_names else []

    config = GNNInitializerConfig(
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        learning_rate=args.lr,
        train_epochs=args.epochs,
        device="cuda",
    )
    initializer = GNNInitializer(config=config)
    initializer.fit(train_samples=train_samples, val_samples=val_samples)

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # Infer input dimension from one benchmark graph.
    from macro_place.graph_features import build_graph_tensors

    in_dim = int(build_graph_tensors(train_samples[0][0]).node_features.shape[1])
    initializer.save_checkpoint(str(checkpoint_path), in_dim=in_dim)

    metadata_path = checkpoint_path.with_suffix(".json")
    metadata = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "depth": args.depth,
        "learning_rate": args.lr,
        "target_mode": args.target_mode,
        "train_benchmarks": train_names,
        "val_benchmarks": val_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    LOGGER.info("Saved training metadata to %s", metadata_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
