"""
Lightweight GNN-based initializer for macro placement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from macro_place.benchmark import Benchmark
from macro_place.graph_features import GraphTensors, build_graph_tensors


LOGGER = logging.getLogger(__name__)


class MeanAggLayer(nn.Module):
    """Simple weighted mean aggregation layer (GraphSAGE-style)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_proj = nn.Linear(in_dim, out_dim)
        self.neigh_proj = nn.Linear(in_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return F.relu(self.self_proj(x))

        src, dst = edge_index[0], edge_index[1]
        weighted_src = x[src] * edge_weight.unsqueeze(1)
        agg = torch.zeros_like(x)
        agg.scatter_add_(0, dst.unsqueeze(1).expand_as(weighted_src), weighted_src)

        norm = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        norm.scatter_add_(0, dst, edge_weight)
        agg = agg / torch.clamp(norm.unsqueeze(1), min=1e-6)
        return F.relu(self.self_proj(x) + self.neigh_proj(agg))


class PlacementGNN(nn.Module):
    """Predict normalized macro center coordinates from graph tensors."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, depth: int = 3):
        super().__init__()
        layers = []
        cur_dim = in_dim
        for _ in range(depth):
            layers.append(MeanAggLayer(cur_dim, hidden_dim))
            cur_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(self, graph: GraphTensors) -> torch.Tensor:
        x = graph.node_features
        for layer in self.layers:
            x = layer(x, graph.edge_index, graph.edge_weight)
        # Predict normalized coordinates in [0, 1].
        return torch.sigmoid(self.out_proj(x))


@dataclass
class GNNInitializerConfig:
    hidden_dim: int = 64
    depth: int = 3
    learning_rate: float = 1e-3
    train_epochs: int = 150
    device: str = "cuda"


class GNNInitializer:
    """Wraps model loading, optional training, and coordinate decoding."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config: Optional[GNNInitializerConfig] = None,
    ):
        self.config = config or GNNInitializerConfig()
        self.model: Optional[PlacementGNN] = None
        self._trained = False
        if checkpoint_path is not None:
            self.try_load_checkpoint(checkpoint_path)

    @property
    def device(self) -> torch.device:
        requested = self.config.device
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _ensure_model(self, in_dim: int) -> None:
        if self.model is None:
            self.model = PlacementGNN(
                in_dim=in_dim,
                hidden_dim=self.config.hidden_dim,
                depth=self.config.depth,
            ).to(self.device)

    def try_load_checkpoint(self, checkpoint_path: str) -> bool:
        path = Path(checkpoint_path)
        if not path.exists():
            LOGGER.info("GNN checkpoint not found at %s; using heuristic fallback", path)
            return False

        payload = torch.load(path, map_location=self.device, weights_only=False)
        in_dim = int(payload["in_dim"])
        self._ensure_model(in_dim)
        assert self.model is not None
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self._trained = True
        LOGGER.info("Loaded GNN checkpoint from %s", path)
        return True

    def save_checkpoint(self, checkpoint_path: str, in_dim: int) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save checkpoint before model initialization")
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"in_dim": in_dim, "state_dict": self.model.state_dict()}, path)
        LOGGER.info("Saved GNN checkpoint to %s", path)

    def fit(
        self,
        train_samples: Sequence[Tuple[Benchmark, torch.Tensor]],
        val_samples: Optional[Sequence[Tuple[Benchmark, torch.Tensor]]] = None,
    ) -> None:
        """
        Train against normalized coordinate targets.

        Targets are `[num_macros, 2]` center coordinates in microns.
        """
        if not train_samples:
            raise ValueError("train_samples must not be empty")

        first_graph = build_graph_tensors(train_samples[0][0])
        in_dim = first_graph.node_features.shape[1]
        self._ensure_model(in_dim)
        assert self.model is not None

        opt = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        loss_fn = nn.SmoothL1Loss()

        train_batches = [
            (build_graph_tensors(benchmark), self._normalize_target(benchmark, target))
            for benchmark, target in train_samples
        ]
        val_batches = [
            (build_graph_tensors(benchmark), self._normalize_target(benchmark, target))
            for benchmark, target in (val_samples or [])
        ]

        self.model.train()
        for epoch in range(self.config.train_epochs):
            total = 0.0
            for graph, target in train_batches:
                graph = self._to_device_graph(graph)
                target = target.to(self.device)
                pred = self.model(graph)
                mask = graph.movable_hard_mask.to(self.device)
                loss = loss_fn(pred[mask], target[mask])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.item())

            if epoch % 25 == 0 or epoch == self.config.train_epochs - 1:
                train_loss = total / max(1, len(train_batches))
                val_loss = self._evaluate_loss(loss_fn, val_batches)
                LOGGER.info(
                    "gnn epoch=%d train_loss=%.5f val_loss=%s",
                    epoch,
                    train_loss,
                    f"{val_loss:.5f}" if val_loss is not None else "n/a",
                )

        self.model.eval()
        self._trained = True

    def initial_place(self, benchmark: Benchmark) -> torch.Tensor:
        """
        Produce an initialization placement.

        If no trained checkpoint is available, uses a deterministic degree-aware
        heuristic fallback to avoid random model behavior.
        """
        graph = build_graph_tensors(benchmark)
        if self.model is None or not self._trained:
            return self._heuristic_fallback(benchmark, graph)

        graph = self._to_device_graph(graph)
        assert self.model is not None
        with torch.no_grad():
            pred_norm = self.model(graph).cpu()
        return self._decode_coordinates(pred_norm, benchmark)

    def _heuristic_fallback(self, benchmark: Benchmark, graph: GraphTensors) -> torch.Tensor:
        placement = benchmark.macro_positions.clone()
        movable = graph.movable_hard_mask
        if not movable.any():
            return placement

        degree = graph.degree.clone()
        degree = degree / torch.clamp(degree.max(), min=1.0)
        movable_idx = torch.where(movable)[0]
        # High-degree macros start closer to center to reduce expected HPWL.
        sorted_idx = sorted(movable_idx.tolist(), key=lambda i: (-degree[i].item(), i))

        n = len(sorted_idx)
        for rank, idx in enumerate(sorted_idx):
            frac = (rank + 0.5) / max(1, n)
            x_norm = 0.2 + 0.6 * frac
            y_norm = 0.8 - 0.6 * frac
            placement[idx, 0] = x_norm * benchmark.canvas_width
            placement[idx, 1] = y_norm * benchmark.canvas_height
        return self._clamp_to_canvas(placement, benchmark)

    def _normalize_target(self, benchmark: Benchmark, target: torch.Tensor) -> torch.Tensor:
        norm = target.clone()
        norm[:, 0] = norm[:, 0] / max(float(benchmark.canvas_width), 1e-6)
        norm[:, 1] = norm[:, 1] / max(float(benchmark.canvas_height), 1e-6)
        return norm

    def _decode_coordinates(self, pred_norm: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        placement = benchmark.macro_positions.clone()
        movable_hard = benchmark.get_movable_mask() & benchmark.get_hard_macro_mask()
        placement[movable_hard, 0] = pred_norm[movable_hard, 0] * benchmark.canvas_width
        placement[movable_hard, 1] = pred_norm[movable_hard, 1] * benchmark.canvas_height
        return self._clamp_to_canvas(placement, benchmark)

    def _clamp_to_canvas(self, placement: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        clamped = placement.clone()
        widths = benchmark.macro_sizes[:, 0]
        heights = benchmark.macro_sizes[:, 1]
        clamped[:, 0] = clamped[:, 0].clamp(min=widths / 2, max=benchmark.canvas_width - widths / 2)
        clamped[:, 1] = clamped[:, 1].clamp(min=heights / 2, max=benchmark.canvas_height - heights / 2)
        clamped[benchmark.macro_fixed] = benchmark.macro_positions[benchmark.macro_fixed]
        return clamped

    def _to_device_graph(self, graph: GraphTensors) -> GraphTensors:
        return GraphTensors(
            node_features=graph.node_features.to(self.device),
            edge_index=graph.edge_index.to(self.device),
            edge_weight=graph.edge_weight.to(self.device),
            degree=graph.degree.to(self.device),
            hard_mask=graph.hard_mask.to(self.device),
            movable_hard_mask=graph.movable_hard_mask.to(self.device),
        )

    def _evaluate_loss(
        self,
        loss_fn: nn.Module,
        batches: Iterable[Tuple[GraphTensors, torch.Tensor]],
    ) -> Optional[float]:
        batches = list(batches)
        if not batches:
            return None
        assert self.model is not None
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for graph, target in batches:
                graph = self._to_device_graph(graph)
                target = target.to(self.device)
                pred = self.model(graph)
                mask = graph.movable_hard_mask.to(self.device)
                total += float(loss_fn(pred[mask], target[mask]).item())
        return total / len(batches)
