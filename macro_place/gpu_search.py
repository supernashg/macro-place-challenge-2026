"""
GPU multi-start local search with batched surrogate objective.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from macro_place.benchmark import Benchmark


LOGGER = logging.getLogger(__name__)

# Module-level cache: benchmark id → (flat_macro_idx, net_ids, num_nets) on CPU.
_NET_TENSOR_CACHE: dict = {}


def _get_net_tensors(benchmark: Benchmark) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Precompute flat macro-index and net-id tensors for vectorised HPWL, cached per benchmark."""
    key = id(benchmark)
    if key not in _NET_TENSOR_CACHE:
        num_macros = benchmark.num_macros
        flat_idx_parts = []
        net_id_parts = []
        net_counter = 0
        for net in benchmark.net_nodes:
            macro_nodes = net[net < num_macros]
            if macro_nodes.numel() <= 1:
                continue
            flat_idx_parts.append(macro_nodes)
            net_id_parts.append(torch.full((macro_nodes.numel(),), net_counter, dtype=torch.long))
            net_counter += 1
        if flat_idx_parts:
            flat_idx = torch.cat(flat_idx_parts)
            net_ids = torch.cat(net_id_parts)
        else:
            flat_idx = torch.zeros(0, dtype=torch.long)
            net_ids = torch.zeros(0, dtype=torch.long)
        _NET_TENSOR_CACHE[key] = (flat_idx, net_ids, net_counter)
    return _NET_TENSOR_CACHE[key]


def _batch_hpwl(candidates: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
    """Vectorised HPWL over all multi-macro nets; no Python loop over nets."""
    flat_idx, net_ids, num_nets = _get_net_tensors(benchmark)
    if num_nets == 0:
        return torch.zeros(candidates.size(0), device=candidates.device)

    device = candidates.device
    flat_idx = flat_idx.to(device)
    net_ids = net_ids.to(device)

    B = candidates.size(0)
    pos = candidates[:, flat_idx, :]                     # [B, total_nodes, 2]
    net_ids_exp = net_ids.unsqueeze(0).expand(B, -1)     # [B, total_nodes]

    INF = torch.finfo(pos.dtype).max
    x_min = torch.full((B, num_nets), INF, device=device)
    x_max = torch.full((B, num_nets), -INF, device=device)
    y_min = torch.full((B, num_nets), INF, device=device)
    y_max = torch.full((B, num_nets), -INF, device=device)

    x_min.scatter_reduce_(1, net_ids_exp, pos[:, :, 0], reduce="amin", include_self=True)
    x_max.scatter_reduce_(1, net_ids_exp, pos[:, :, 0], reduce="amax", include_self=True)
    y_min.scatter_reduce_(1, net_ids_exp, pos[:, :, 1], reduce="amin", include_self=True)
    y_max.scatter_reduce_(1, net_ids_exp, pos[:, :, 1], reduce="amax", include_self=True)

    return ((x_max - x_min) + (y_max - y_min)).sum(dim=1)


def _clamp_candidates(candidates: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
    widths = benchmark.macro_sizes[:, 0].to(candidates.device)
    heights = benchmark.macro_sizes[:, 1].to(candidates.device)
    x_min = widths / 2
    x_max = benchmark.canvas_width - widths / 2
    y_min = heights / 2
    y_max = benchmark.canvas_height - heights / 2

    candidates[:, :, 0] = torch.maximum(candidates[:, :, 0], x_min.unsqueeze(0))
    candidates[:, :, 0] = torch.minimum(candidates[:, :, 0], x_max.unsqueeze(0))
    candidates[:, :, 1] = torch.maximum(candidates[:, :, 1], y_min.unsqueeze(0))
    candidates[:, :, 1] = torch.minimum(candidates[:, :, 1], y_max.unsqueeze(0))

    fixed = benchmark.macro_fixed.to(candidates.device)
    if fixed.any():
        base = benchmark.macro_positions.to(candidates.device)
        candidates[:, fixed] = base[fixed].unsqueeze(0)
    return candidates


def _pairwise_overlap_area_hard(candidates: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
    """
    Compute batched hard-macro overlap area penalty.

    Returns:
        overlap area per candidate shape [B].
    """
    num_hard = benchmark.num_hard_macros
    if num_hard <= 1:
        return torch.zeros(candidates.size(0), device=candidates.device)

    pos = candidates[:, :num_hard, :]
    sizes = benchmark.macro_sizes[:num_hard].to(candidates.device)
    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0

    x = pos[:, :, 0]
    y = pos[:, :, 1]

    dx = torch.abs(x.unsqueeze(2) - x.unsqueeze(1))
    dy = torch.abs(y.unsqueeze(2) - y.unsqueeze(1))

    sep_x = half_w.unsqueeze(0).unsqueeze(2) + half_w.unsqueeze(0).unsqueeze(1)
    sep_y = half_h.unsqueeze(0).unsqueeze(2) + half_h.unsqueeze(0).unsqueeze(1)

    overlap_x = torch.clamp(sep_x - dx, min=0.0)
    overlap_y = torch.clamp(sep_y - dy, min=0.0)
    overlap = overlap_x * overlap_y

    # Use upper triangle only.
    tri_mask = torch.triu(
        torch.ones((num_hard, num_hard), dtype=torch.bool, device=candidates.device),
        diagonal=1,
    )
    return overlap[:, tri_mask].sum(dim=1)


def surrogate_proxy_cost_batch(
    candidates: torch.Tensor,
    benchmark: Benchmark,
    wirelength_weight: float = 1.0,
    overlap_weight: float = 100.0,
    boundary_weight: float = 10.0,
) -> torch.Tensor:
    """
    Batched differentiable surrogate objective for local search ranking.

    Includes:
      - net HPWL surrogate (macro-only net projection),
      - hard overlap area penalty,
      - boundary overflow penalty.
    """
    device = candidates.device

    hpwl = _batch_hpwl(candidates, benchmark)
    overlap = _pairwise_overlap_area_hard(candidates, benchmark)

    widths = benchmark.macro_sizes[:, 0].to(device)
    heights = benchmark.macro_sizes[:, 1].to(device)
    x = candidates[:, :, 0]
    y = candidates[:, :, 1]
    left = torch.clamp(widths.unsqueeze(0) / 2.0 - x, min=0.0)
    right = torch.clamp(x - (benchmark.canvas_width - widths.unsqueeze(0) / 2.0), min=0.0)
    bottom = torch.clamp(heights.unsqueeze(0) / 2.0 - y, min=0.0)
    top = torch.clamp(y - (benchmark.canvas_height - heights.unsqueeze(0) / 2.0), min=0.0)
    boundary = (left + right + bottom + top).sum(dim=1)

    return wirelength_weight * hpwl + overlap_weight * overlap + boundary_weight * boundary


@dataclass
class GPUMultiStartConfig:
    num_starts: int = 32
    steps: int = 80
    step_size: float = 0.06
    noise_scale: float = 0.12
    swap_fraction: float = 0.1
    seed: int = 7
    device: str = "cuda"


class GPUMultiStartRefiner:
    """Multi-start search with batched random perturbation + swap moves."""

    def __init__(self, config: Optional[GPUMultiStartConfig] = None):
        self.config = config or GPUMultiStartConfig()

    @property
    def device(self) -> torch.device:
        requested = self.config.device
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def refine(self, initial: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        device = self.device
        generator = torch.Generator(device=device)
        generator.manual_seed(self.config.seed)

        initial = initial.to(device)
        movable_hard = (benchmark.get_movable_mask() & benchmark.get_hard_macro_mask()).to(device)
        movable_idx = torch.where(movable_hard)[0]

        if movable_idx.numel() == 0:
            return initial.cpu()

        batch = initial.unsqueeze(0).repeat(self.config.num_starts, 1, 1)
        canvas_diag = (benchmark.canvas_width**2 + benchmark.canvas_height**2) ** 0.5
        noise = torch.randn(
            (self.config.num_starts, movable_idx.numel(), 2),
            device=device,
            generator=generator,
        )
        batch[:, movable_idx] = batch[:, movable_idx] + noise * (self.config.noise_scale * canvas_diag)
        batch = _clamp_candidates(batch, benchmark)

        best_batch = batch.clone()
        best_cost = surrogate_proxy_cost_batch(best_batch, benchmark)

        for step in range(self.config.steps):
            proposal = best_batch.clone()
            delta = torch.randn(
                (self.config.num_starts, movable_idx.numel(), 2),
                device=device,
                generator=generator,
            )
            proposal[:, movable_idx] = proposal[:, movable_idx] + delta * (
                self.config.step_size * canvas_diag
            )

            if step % 8 == 0 and movable_idx.numel() > 1:
                proposal = self._random_swaps(proposal, movable_idx, generator)

            proposal = _clamp_candidates(proposal, benchmark)
            prop_cost = surrogate_proxy_cost_batch(proposal, benchmark)
            improve = prop_cost < best_cost
            best_batch[improve] = proposal[improve]
            best_cost[improve] = prop_cost[improve]

        best_idx = torch.argmin(best_cost)
        LOGGER.debug("multi-start best surrogate cost %.4f", float(best_cost[best_idx].item()))
        return best_batch[best_idx].detach().cpu()

    def _random_swaps(
        self,
        proposal: torch.Tensor,
        movable_idx: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        B = proposal.size(0)
        n = movable_idx.numel()
        swaps = max(1, int(self.config.swap_fraction * n))
        device = proposal.device
        batch_range = torch.arange(B, device=device)

        # Generate all swap pairs at once: [swaps, B, 2] indices into movable_idx.
        pairs = torch.randint(0, n, (swaps, B, 2), generator=generator, device=device)

        for s in range(swaps):
            local_a = pairs[s, :, 0]  # [B]
            local_b = pairs[s, :, 1]  # [B]
            glob_a = movable_idx[local_a]  # [B]
            glob_b = movable_idx[local_b]  # [B]
            same = (glob_a == glob_b).unsqueeze(1)  # [B, 1]

            pos_a = proposal[batch_range, glob_a]  # [B, 2]
            pos_b = proposal[batch_range, glob_b]  # [B, 2]
            proposal[batch_range, glob_a] = torch.where(same, pos_a, pos_b)
            proposal[batch_range, glob_b] = torch.where(same, pos_b, pos_a)

        return proposal
