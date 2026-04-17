import torch

from macro_place.benchmark import Benchmark
from macro_place.gnn_initializer import GNNInitializer
from macro_place.gpu_search import GPUMultiStartConfig, GPUMultiStartRefiner
from macro_place.graph_features import build_graph_tensors, split_benchmarks_by_name
from macro_place.legalization import legalize_hard_macros
from macro_place.utils import validate_placement


def _toy_benchmark() -> Benchmark:
    return Benchmark(
        name="toy",
        canvas_width=10.0,
        canvas_height=10.0,
        num_macros=3,
        num_hard_macros=3,
        num_soft_macros=0,
        macro_positions=torch.tensor(
            [
                [2.0, 2.0],
                [2.2, 2.0],
                [2.4, 2.0],
            ],
            dtype=torch.float32,
        ),
        macro_sizes=torch.tensor(
            [
                [2.0, 2.0],
                [2.0, 2.0],
                [2.0, 2.0],
            ],
            dtype=torch.float32,
        ),
        macro_fixed=torch.tensor([False, False, False]),
        macro_names=["m0", "m1", "m2"],
        num_nets=2,
        net_nodes=[torch.tensor([0, 1]), torch.tensor([1, 2])],
        net_weights=torch.tensor([1.0, 1.0]),
        grid_rows=4,
        grid_cols=4,
        hard_macro_indices=[0, 1, 2],
        soft_macro_indices=[],
    )


def test_graph_features_shapes():
    benchmark = _toy_benchmark()
    graph = build_graph_tensors(benchmark)
    assert graph.node_features.shape[0] == benchmark.num_macros
    assert graph.node_features.shape[1] >= 8
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_weight.shape[0] == graph.edge_index.shape[1]


def test_split_benchmarks_by_name():
    train, val = split_benchmarks_by_name(["ibm03", "ibm01", "ibm18", "ibm12"], val_count=2)
    assert train == ["ibm01", "ibm03"]
    assert val == ["ibm12", "ibm18"]


def test_legalization_makes_overlapping_toy_valid():
    benchmark = _toy_benchmark()
    legalized = legalize_hard_macros(benchmark.macro_positions.clone(), benchmark, gap=1e-3)
    is_valid, violations = validate_placement(legalized, benchmark, check_overlaps=True)
    assert is_valid, violations


def test_gnn_initializer_and_gpu_refiner_shapes():
    benchmark = _toy_benchmark()
    init = GNNInitializer(checkpoint_path="outputs/models/nonexistent.pt")
    placement = init.initial_place(benchmark)
    assert placement.shape == (benchmark.num_macros, 2)

    refiner = GPUMultiStartRefiner(
        GPUMultiStartConfig(
            num_starts=4,
            steps=5,
            step_size=0.02,
            noise_scale=0.03,
            device="cpu",
        )
    )
    refined = refiner.refine(placement, benchmark)
    assert refined.shape == placement.shape
