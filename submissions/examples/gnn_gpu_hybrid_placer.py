"""
GNN + GPU Search Hybrid Placer.

Pipeline:
1) GNN-based coarse initialization (or deterministic heuristic fallback),
2) GPU batched multi-start refinement,
3) deterministic hard-macro legalization,
4) legal-only local improvement.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from macro_place.benchmark import Benchmark
from macro_place.gnn_initializer import GNNInitializer
from macro_place.gpu_search import GPUMultiStartConfig, GPUMultiStartRefiner, surrogate_proxy_cost_batch
from macro_place.legalization import LegalLocalSearchImprover, LocalImproveConfig, legalize_hard_macros
from macro_place.utils import validate_placement


LOGGER = logging.getLogger(__name__)


class GNNGpuHybridPlacer:
    """Submission-ready hybrid placer with search-only fallback."""

    def __init__(
        self,
        checkpoint_path: str = "outputs/models/gnn_initializer.pt",
        seed: int = 7,
    ):
        self.gnn_initializer = GNNInitializer(checkpoint_path=checkpoint_path)
        self.refiner = GPUMultiStartRefiner(
            GPUMultiStartConfig(
                num_starts=8,
                steps=16,
                step_size=0.04,
                noise_scale=0.08,
                swap_fraction=0.08,
                seed=seed,
                device="cuda",
            )
        )
        self.local_improver = LegalLocalSearchImprover(
            LocalImproveConfig(step_fractions=(0.01,), max_passes=0)
        )
        self.seed = seed

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        gnn_init = self.gnn_initializer.initial_place(benchmark)
        gnn_candidate = self._run_pipeline(gnn_init, benchmark)
        fallback_candidate = benchmark.macro_positions.clone()

        # Explicit fallback path only if GNN path is not legal/usable.
        gnn_valid, _ = validate_placement(gnn_candidate, benchmark, check_overlaps=True)
        if not gnn_valid:
            fallback_candidate = self._run_pipeline(benchmark.macro_positions.clone(), benchmark)

        selected = self._select_better(gnn_candidate, fallback_candidate, benchmark)
        is_valid, violations = validate_placement(selected, benchmark, check_overlaps=True)
        if not is_valid:
            LOGGER.warning("Selected candidate invalid (%s); using greedy legal fallback", violations[:3])
            return self._greedy_legal_fallback(benchmark)
        return selected

    def _run_pipeline(self, init: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        refined = self.refiner.refine(init, benchmark)
        try:
            legalized = legalize_hard_macros(refined, benchmark, gap=1e-3)
        except RuntimeError as exc:
            LOGGER.warning("Legalization failed (%s); pipeline will fall back to greedy.", exc)
            return refined
        # Keep runtime predictable on largest designs.
        if benchmark.num_hard_macros <= 320:
            return self.local_improver.improve(legalized, benchmark)
        return legalized

    def _select_better(self, a: torch.Tensor, b: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        batch = torch.stack([a, b], dim=0)
        scores = surrogate_proxy_cost_batch(batch, benchmark)
        best_idx = int(torch.argmin(scores).item())
        return batch[best_idx]

    def _greedy_legal_fallback(self, benchmark: Benchmark) -> torch.Tensor:
        placement = benchmark.macro_positions.clone()
        movable = benchmark.get_movable_mask() & benchmark.get_hard_macro_mask()
        movable_indices = torch.where(movable)[0].tolist()
        sizes = benchmark.macro_sizes
        canvas_w = benchmark.canvas_width
        canvas_h = benchmark.canvas_height
        movable_indices.sort(key=lambda i: -sizes[i, 1].item())

        gap = 0.001
        cursor_x = 0.0
        cursor_y = 0.0
        row_height = 0.0
        for idx in movable_indices:
            w = sizes[idx, 0].item()
            h = sizes[idx, 1].item()
            if cursor_x + w > canvas_w:
                cursor_x = 0.0
                cursor_y += row_height + gap
                row_height = 0.0
            if cursor_y + h > canvas_h:
                # Keep macro in-bounds as a hard last resort.
                placement[idx, 0] = min(canvas_w - w / 2, max(w / 2, cursor_x + w / 2))
                placement[idx, 1] = min(canvas_h - h / 2, max(h / 2, cursor_y + h / 2))
                continue
            placement[idx, 0] = cursor_x + w / 2
            placement[idx, 1] = cursor_y + h / 2
            cursor_x += w + gap
            row_height = max(row_height, h)

        placement[benchmark.macro_fixed] = benchmark.macro_positions[benchmark.macro_fixed]
        return placement


if __name__ == "__main__":
    # Quick manual sanity check:
    # uv run evaluate submissions/examples/gnn_gpu_hybrid_placer.py -b ibm01
    checkpoint = Path("outputs/models/gnn_initializer.pt")
    if not checkpoint.exists():
        LOGGER.warning("Checkpoint %s not found; heuristic fallback will be used.", checkpoint)
