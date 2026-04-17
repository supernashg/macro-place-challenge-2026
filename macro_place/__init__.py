"""
macro_place – Macro Placement Challenge toolkit.

Install with:
    uv sync

Then import anywhere:
    from macro_place.loader import load_benchmark_from_dir
    from macro_place.objective import compute_proxy_cost
    from macro_place.utils import validate_placement
    from macro_place.benchmark import Benchmark
"""

from macro_place.benchmark import Benchmark
from macro_place.gnn_initializer import GNNInitializer, GNNInitializerConfig
from macro_place.gpu_search import GPUMultiStartConfig, GPUMultiStartRefiner
from macro_place.graph_features import GraphTensors, build_graph_tensors, split_benchmarks_by_name
from macro_place.legalization import LegalLocalSearchImprover, LocalImproveConfig, legalize_hard_macros

try:
    from macro_place.loader import load_benchmark, load_benchmark_from_dir
    from macro_place.objective import compute_proxy_cost, compute_overlap_metrics
except ModuleNotFoundError:
    # Keep light-weight imports usable even when evaluator dependencies are unavailable.
    load_benchmark = None
    load_benchmark_from_dir = None
    compute_proxy_cost = None
    compute_overlap_metrics = None

from macro_place.utils import validate_placement, visualize_placement

__all__ = [
    "Benchmark",
    "GraphTensors",
    "build_graph_tensors",
    "split_benchmarks_by_name",
    "GNNInitializer",
    "GNNInitializerConfig",
    "GPUMultiStartConfig",
    "GPUMultiStartRefiner",
    "legalize_hard_macros",
    "LegalLocalSearchImprover",
    "LocalImproveConfig",
    "load_benchmark",
    "load_benchmark_from_dir",
    "compute_proxy_cost",
    "compute_overlap_metrics",
    "validate_placement",
    "visualize_placement",
]
