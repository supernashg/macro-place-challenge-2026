"""
Graph feature construction helpers for learning-based placers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

from macro_place.benchmark import Benchmark


@dataclass
class GraphTensors:
    """Graph tensors used by the lightweight GNN initializer."""

    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    degree: torch.Tensor
    hard_mask: torch.Tensor
    movable_hard_mask: torch.Tensor


def _build_pairwise_edges(benchmark: Benchmark) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build weighted undirected edges from hypergraph nets.

    Each net contributes +1 weight to all macro pairs participating in that net.
    Ports are excluded from learned graph nodes because the benchmark tensor stores
    only macros as optimization nodes.
    """
    pair_weights: Dict[Tuple[int, int], float] = {}
    num_macros = benchmark.num_macros

    for net in benchmark.net_nodes:
        # Keep macro nodes only and deduplicate.
        nodes = torch.unique(net[net < num_macros])
        if nodes.numel() <= 1:
            continue
        node_list = nodes.tolist()
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                a = int(node_list[i])
                b = int(node_list[j])
                key = (a, b) if a < b else (b, a)
                pair_weights[key] = pair_weights.get(key, 0.0) + 1.0

    if not pair_weights:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.float32)

    directed_edges: List[Tuple[int, int]] = []
    directed_weights: List[float] = []
    for (a, b), weight in pair_weights.items():
        directed_edges.append((a, b))
        directed_weights.append(weight)
        directed_edges.append((b, a))
        directed_weights.append(weight)

    edge_index = torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(directed_weights, dtype=torch.float32)
    return edge_index, edge_weight


def build_graph_tensors(benchmark: Benchmark) -> GraphTensors:
    """Convert a benchmark into graph tensors for GNN inference/training."""
    num_macros = benchmark.num_macros
    hard_mask = benchmark.get_hard_macro_mask()
    movable_hard_mask = hard_mask & benchmark.get_movable_mask()

    widths = benchmark.macro_sizes[:, 0]
    heights = benchmark.macro_sizes[:, 1]
    areas = widths * heights
    aspect_ratio = widths / torch.clamp(heights, min=1e-6)

    norm_x = benchmark.macro_positions[:, 0] / max(float(benchmark.canvas_width), 1e-6)
    norm_y = benchmark.macro_positions[:, 1] / max(float(benchmark.canvas_height), 1e-6)

    edge_index, edge_weight = _build_pairwise_edges(benchmark)
    degree = torch.zeros(num_macros, dtype=torch.float32)
    if edge_index.numel() > 0:
        degree.scatter_add_(0, edge_index[0], edge_weight)
    max_degree = torch.clamp(degree.max(), min=1.0)
    degree_norm = degree / max_degree

    node_features = torch.stack(
        [
            widths / max(float(benchmark.canvas_width), 1e-6),
            heights / max(float(benchmark.canvas_height), 1e-6),
            areas / max(float(benchmark.canvas_width * benchmark.canvas_height), 1e-6),
            torch.log(torch.clamp(aspect_ratio, min=1e-6)),
            degree_norm,
            hard_mask.float(),
            benchmark.macro_fixed.float(),
            norm_x,
            norm_y,
        ],
        dim=1,
    )

    return GraphTensors(
        node_features=node_features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        degree=degree,
        hard_mask=hard_mask,
        movable_hard_mask=movable_hard_mask,
    )


def split_benchmarks_by_name(
    benchmark_names: Sequence[str],
    val_count: int = 4,
) -> Tuple[List[str], List[str]]:
    """
    Deterministic benchmark-wise split for train/validation.

    The split is alphabetical and benchmark-level (not random sample-level),
    which reduces leakage across variations of the same design.
    """
    names = sorted(set(benchmark_names))
    val_count = max(1, min(val_count, len(names) - 1)) if len(names) > 1 else 0
    if val_count == 0:
        return names, []
    val_names = names[-val_count:]
    train_names = names[:-val_count]
    return train_names, val_names
