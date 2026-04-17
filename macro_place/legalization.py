"""
Deterministic hard-macro legalization and legal-only local improvements.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from macro_place.benchmark import Benchmark
from macro_place.gpu_search import surrogate_proxy_cost_batch


LOGGER = logging.getLogger(__name__)


def _bbox_from_center(
    x: float,
    y: float,
    w: float,
    h: float,
    gap: float,
) -> Tuple[float, float, float, float]:
    return (x - w / 2 - gap, x + w / 2 + gap, y - h / 2 - gap, y + h / 2 + gap)


def _overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[0] >= b[1] or a[1] <= b[0] or a[2] >= b[3] or a[3] <= b[2])


def _is_legal_hard(placement: torch.Tensor, benchmark: Benchmark, gap: float) -> bool:
    num_hard = benchmark.num_hard_macros
    widths = benchmark.macro_sizes[:num_hard, 0]
    heights = benchmark.macro_sizes[:num_hard, 1]
    x = placement[:num_hard, 0]
    y = placement[:num_hard, 1]

    if ((x - widths / 2) < 0).any() or ((x + widths / 2) > benchmark.canvas_width).any():
        return False
    if ((y - heights / 2) < 0).any() or ((y + heights / 2) > benchmark.canvas_height).any():
        return False

    for i in range(num_hard):
        bi = _bbox_from_center(
            x=float(x[i].item()),
            y=float(y[i].item()),
            w=float(widths[i].item()),
            h=float(heights[i].item()),
            gap=gap,
        )
        for j in range(i + 1, num_hard):
            bj = _bbox_from_center(
                x=float(x[j].item()),
                y=float(y[j].item()),
                w=float(widths[j].item()),
                h=float(heights[j].item()),
                gap=gap,
            )
            if _overlap(bi, bj):
                return False
    return True


def legalize_hard_macros(
    placement: torch.Tensor,
    benchmark: Benchmark,
    gap: float = 1e-3,
) -> torch.Tensor:
    """
    Deterministic bottom-left legalization for hard macros.

    Fixed hard macros are treated as immovable obstacles.
    """
    legalized = placement.clone()
    num_hard = benchmark.num_hard_macros
    sizes = benchmark.macro_sizes[:num_hard]
    hard_fixed = benchmark.macro_fixed[:num_hard]
    movable_indices = [i for i in range(num_hard) if not bool(hard_fixed[i].item())]

    # Sort larger macros first for better packing robustness.
    movable_indices.sort(key=lambda i: float(-(sizes[i, 0] * sizes[i, 1]).item()))

    placed_boxes: List[Tuple[float, float, float, float]] = []
    y_candidates = [0.0]
    x_candidates = [0.0]

    # Seed obstacle set with fixed hard macros.
    for i in range(num_hard):
        if not bool(hard_fixed[i].item()):
            continue
        x, y = legalized[i].tolist()
        w, h = sizes[i].tolist()
        box = _bbox_from_center(x=x, y=y, w=w, h=h, gap=gap)
        placed_boxes.append(box)
        x_candidates.append(box[1])
        y_candidates.append(box[3])

    for idx in movable_indices:
        w, h = sizes[idx].tolist()
        found = False

        for y0 in sorted(set(y_candidates)):
            cy = y0 + h / 2
            if cy + h / 2 > benchmark.canvas_height:
                continue
            for x0 in sorted(set(x_candidates)):
                cx = x0 + w / 2
                if cx + w / 2 > benchmark.canvas_width:
                    continue
                candidate = _bbox_from_center(x=cx, y=cy, w=w, h=h, gap=gap)
                if any(_overlap(candidate, existing) for existing in placed_boxes):
                    continue
                legalized[idx, 0] = cx
                legalized[idx, 1] = cy
                placed_boxes.append(candidate)
                x_candidates.append(candidate[1])
                y_candidates.append(candidate[3])
                found = True
                break
            if found:
                break

        if not found:
            # Deterministic bounded fallback over anchor combinations.
            # Avoids unbounded raster scans on large canvases.
            px, py = placement[idx].tolist()
            fallback_x = sorted(set([0.0, px - w / 2, px + w / 2] + x_candidates))
            fallback_y = sorted(set([0.0, py - h / 2, py + h / 2] + y_candidates))
            for y0 in fallback_y:
                cy = max(h / 2, min(y0 + h / 2, benchmark.canvas_height - h / 2))
                for x0 in fallback_x:
                    cx = max(w / 2, min(x0 + w / 2, benchmark.canvas_width - w / 2))
                    candidate = _bbox_from_center(x=cx, y=cy, w=w, h=h, gap=gap)
                    if any(_overlap(candidate, existing) for existing in placed_boxes):
                        continue
                    legalized[idx, 0] = cx
                    legalized[idx, 1] = cy
                    placed_boxes.append(candidate)
                    found = True
                    break
                if found:
                    break

        if not found:
            LOGGER.warning(
                "Primary legalizer failed at macro %d; switching to shelf fallback.",
                idx,
            )
            return _shelf_fallback_legalization(placement, benchmark, gap)

    if not _is_legal_hard(legalized, benchmark, gap=gap):
        LOGGER.warning("Primary legalizer produced illegal placement; using shelf fallback.")
        return _shelf_fallback_legalization(placement, benchmark, gap)
    return legalized


def _shelf_fallback_legalization(
    placement: torch.Tensor,
    benchmark: Benchmark,
    gap: float,
) -> torch.Tensor:
    """Robust deterministic shelf-packing fallback."""
    legalized = placement.clone()
    num_hard = benchmark.num_hard_macros
    sizes = benchmark.macro_sizes[:num_hard]
    hard_fixed = benchmark.macro_fixed[:num_hard]

    occupied: List[Tuple[float, float, float, float]] = []
    for i in range(num_hard):
        if not bool(hard_fixed[i].item()):
            continue
        x, y = legalized[i].tolist()
        w, h = sizes[i].tolist()
        occupied.append(_bbox_from_center(x=x, y=y, w=w, h=h, gap=gap))

    movable_indices = [i for i in range(num_hard) if not bool(hard_fixed[i].item())]
    movable_indices.sort(key=lambda i: float(-sizes[i, 1].item()))

    cursor_x = 0.0
    cursor_y = 0.0
    row_height = 0.0

    for idx in movable_indices:
        w, h = sizes[idx].tolist()
        placed = False
        attempts = 0
        shift = max(gap, min(w, benchmark.canvas_width) / 10.0)

        while not placed:
            attempts += 1
            if attempts > 10000:
                raise RuntimeError("Shelf fallback legalization exceeded attempt budget.")

            if cursor_x + w > benchmark.canvas_width:
                cursor_x = 0.0
                cursor_y += row_height + gap
                row_height = 0.0
                continue
            if cursor_y + h > benchmark.canvas_height:
                raise RuntimeError("Shelf fallback legalization ran out of vertical space.")

            cx = cursor_x + w / 2
            cy = cursor_y + h / 2
            cand = _bbox_from_center(x=cx, y=cy, w=w, h=h, gap=gap)
            if any(_overlap(cand, box) for box in occupied):
                cursor_x += shift
                continue

            legalized[idx, 0] = cx
            legalized[idx, 1] = cy
            occupied.append(cand)
            cursor_x += w + gap
            row_height = max(row_height, h)
            placed = True

    if not _is_legal_hard(legalized, benchmark, gap=gap):
        raise RuntimeError("Shelf fallback legalization failed to produce legal placement.")
    return legalized


@dataclass
class LocalImproveConfig:
    step_fractions: Tuple[float, float] = (0.01, 0.03)
    max_passes: int = 2
    gap: float = 1e-3


class LegalLocalSearchImprover:
    """Greedy legal-only local search using surrogate objective."""

    def __init__(self, config: Optional[LocalImproveConfig] = None):
        self.config = config or LocalImproveConfig()

    def improve(self, placement: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        current = placement.clone()
        num_hard = benchmark.num_hard_macros
        movable = benchmark.get_movable_mask() & benchmark.get_hard_macro_mask()
        movable_idx = [i for i in range(num_hard) if bool(movable[i].item())]

        if not movable_idx:
            return current

        base_cost = float(
            surrogate_proxy_cost_batch(current.unsqueeze(0), benchmark).squeeze(0).item()
        )

        for _ in range(self.config.max_passes):
            improved_any = False
            for idx in movable_idx:
                w, h = benchmark.macro_sizes[idx].tolist()
                offsets = self._offsets_for_macro(w, h, benchmark)
                best_local = current[idx].clone()
                best_cost = base_cost
                for dx, dy in offsets:
                    trial = current.clone()
                    trial[idx, 0] = trial[idx, 0] + dx
                    trial[idx, 1] = trial[idx, 1] + dy
                    trial = self._clamp_single(trial, idx, benchmark)
                    if not _is_legal_hard(trial, benchmark, self.config.gap):
                        continue
                    cost = float(
                        surrogate_proxy_cost_batch(
                            trial.unsqueeze(0),
                            benchmark,
                        )[0].item()
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_local = trial[idx].clone()
                if best_cost < base_cost:
                    current[idx] = best_local
                    base_cost = best_cost
                    improved_any = True
            if not improved_any:
                break

        if not _is_legal_hard(current, benchmark, self.config.gap):
            LOGGER.warning("Local improvement broke legality; returning original placement")
            return placement
        return current

    def _offsets_for_macro(self, w: float, h: float, benchmark: Benchmark) -> List[Tuple[float, float]]:
        scale = max(benchmark.canvas_width, benchmark.canvas_height)
        offsets = []
        for frac in self.config.step_fractions:
            step = frac * scale
            offsets.extend(
                [
                    (step, 0.0),
                    (-step, 0.0),
                    (0.0, step),
                    (0.0, -step),
                    (step, step),
                    (step, -step),
                    (-step, step),
                    (-step, -step),
                    (0.0, 0.0),
                ]
            )
        return offsets

    def _clamp_single(self, placement: torch.Tensor, idx: int, benchmark: Benchmark) -> torch.Tensor:
        out = placement.clone()
        w, h = benchmark.macro_sizes[idx]
        out[idx, 0] = out[idx, 0].clamp(min=w / 2, max=benchmark.canvas_width - w / 2)
        out[idx, 1] = out[idx, 1].clamp(min=h / 2, max=benchmark.canvas_height - h / 2)
        out[benchmark.macro_fixed] = benchmark.macro_positions[benchmark.macro_fixed]
        return out
