---
name: Consolidated GNN GPU Plan
overview: Merge the two existing GNN+heuristic plans into one implementation-ready roadmap aligned with the current `macro_place` repository, strict overlap/runtime constraints, and practical reuse of public repositories for architecture guidance.
todos:
  - id: baseline-instrumentation
    content: Establish reproducible baseline metrics/runtime harness aligned with scripts/evaluate and smoke tests.
    status: completed
  - id: gnn-init-module
    content: Implement graph feature builder + GNN initializer with benchmark-wise validation protocol.
    status: completed
  - id: gpu-multistart
    content: Add GPU multi-start batched refinement with deterministic seeds and vectorized objective evaluation.
    status: completed
  - id: legalization-local-search
    content: Implement deterministic legalization and legal-only local improvement with hard overlap/boundary guarantees.
    status: completed
  - id: integration-ablation
    content: Integrate submission entrypoint, run full ablations, and produce final benchmark/tuning report.
    status: completed
isProject: false
---

# Consolidated GNN + GPU Search Implementation Plan

## Goal and Non-Negotiable Constraints

- Build a competition-ready macro placer with pipeline: GNN initialization -> GPU multi-start refinement -> deterministic legalization -> local improvement.
- Must satisfy:
  - strict zero-overlap hard macro legality,
  - under-1-hour runtime per benchmark,
  - measurable proxy improvement over current simple baselines.
- Keep all implementation aligned to existing repo entrypoints and package APIs:
  - [README.md](README.md)
  - [SETUP.md](SETUP.md)
  - [macro_place](macro_place)
  - [scripts/evaluate](scripts/evaluate)

## Existing Plan Merge Decisions

- Use [docs/gnn_gpu_search_strategy.md](docs/gnn_gpu_search_strategy.md) as the execution backbone (phased delivery, runtime focus).
- Import [docs/baseline_design_GNN_heuristic_refinement_plan.md](docs/baseline_design_GNN_heuristic_refinement_plan.md) modular decomposition ideas, but map them into existing package structure rather than creating a new top-level `macro_placement/` tree.
- Remove ambiguity by defining concrete interfaces, acceptance gates, and fallback rules for each phase.

## Public Repository Reuse Strategy

- Primary references:
  - [AI4EDA-LaMPlace](https://github.com/MIRALab-USTC/AI4EDA-LaMPlace): graph feature/loss ideas and training workflow.
  - [DeepTH](https://github.com/CMACH508/DeepTH): graph-cluster-refine hybrid patterns.
  - [TILOS MacroPlacement](https://github.com/TILOS-AI-Institute/MacroPlacement): benchmark semantics and evaluation assumptions.
  - [DREAMPlace](https://github.com/limbo018/DREAMPlace): GPU analytical refinement concepts.
- Secondary references for design inspiration only:
  - [Circuit Training](https://github.com/google-research/circuit_training)
  - [awesome-ai4eda](https://github.com/Thinklab-SJTU/awesome-ai4eda)
- Scope control:
  - No custom CUDA kernels in v1 unless profiling proves a hard bottleneck.
  - No RL integration in v1.

## Target Architecture (Repository-Aligned)

```mermaid
flowchart LR
    netlist[BenchmarkNetlist] --> loader[macro_place_loader]
    loader --> graphBuilder[GraphFeatureBuilder]
    graphBuilder --> gnnInit[GNNInitializer]
    gnnInit --> multiStart[GPUMultiStartRefiner]
    multiStart --> legalizer[DeterministicLegalizer]
    legalizer --> localImprove[LocalSearchImprover]
    localImprove --> evaluator[macro_place_objective]
    evaluator --> output[FinalPlacement]
    multiStart --> fallback[SearchOnlyFallback]
    fallback --> legalizer
```



## Phase Plan with Hard Gates

### Phase 0: Baseline and Instrumentation (2-3 days)

- Deliverables:
  - Reproducible benchmark runner and metric logger using [scripts/evaluate](scripts/evaluate).
  - Baseline table for chosen validation set (ibm01/ibm06/ibm12/ibm18 minimum).
- Files to touch:
  - [scripts](scripts)
  - [macro_place/objective.py](macro_place/objective.py)
  - [test/test_smoke.py](test/test_smoke.py)
- Exit gate:
  - Baseline metrics and runtimes captured in one report; no regressions in current smoke tests.

### Phase 1: Graph + GNN Initializer (4-6 days)

- Deliverables:
  - Graph construction API from benchmark netlist state.
  - GNN model (start with GraphSAGE/GATv2) that predicts coarse macro coordinates or regions.
  - Training/validation split protocol across IBM benchmarks to reduce overfitting.
- Files to add/update (within existing package):
  - [macro_place/loader.py](macro_place/loader.py)
  - [macro_place/utils.py](macro_place/utils.py)
  - new training module under [scripts](scripts) or [macro_place](macro_place)
- Exit gate:
  - GNN initialization beats random initialization by predefined margin on held-out set.

### Phase 2: GPU Multi-Start Refinement (4-6 days)

- Deliverables:
  - Batched candidate refinement on GPU tensors (32-64 candidates configurable).
  - Vectorized cost computation and perturbation operators (shift/swap/micro-anneal).
  - Deterministic seed control for reproducible comparisons.
- Files to touch:
  - [macro_place/objective.py](macro_place/objective.py)
  - new refinement/search module under [macro_place](macro_place)
- Exit gate:
  - At least one GPU-refined candidate improves over GNN-only median on validation set; runtime remains within budget envelope.

### Phase 3: Deterministic Legalization + Local Improvement (3-4 days)

- Deliverables:
  - Hard legalization pass that guarantees: in-boundary + zero-overlap.
  - Post-legalization local search that only accepts strictly improving, legal moves.
  - Explicit fallback: if GNN path fails quality/validity, run search-only pipeline.
- Files to touch:
  - [macro_place/_plc.py](macro_place/_plc.py)
  - [macro_place/def_writer.py](macro_place/def_writer.py)
  - new legalization/local-search modules under [macro_place](macro_place)
- Exit gate:
  - 0 overlaps across full validation suite, with stable runtime and no crashes.

### Phase 4: Integration, Ablations, Submission Packaging (3-4 days)

- Deliverables:
  - Single entrypoint placer compatible with submission harness under [submissions](submissions).
  - Ablations: random vs GNN init, single-start vs multi-start, with/without local improvement.
  - Final benchmark report and tuning checklist.
- Files to touch:
  - [submissions/examples](submissions/examples)
  - [README.md](README.md)
  - [SETUP.md](SETUP.md)
- Exit gate:
  - End-to-end run on all IBM benchmarks completes within per-benchmark time limit; legality constraints met.

## Explicit Acceptance Criteria (Removes Ambiguity)

- Correctness:
  - zero hard-macro overlaps on every benchmark run,
  - all macros within canvas bounds.
- Performance:
  - under-1-hour per benchmark hard cap,
  - target operational budget: 10-30 minutes median.
- Quality:
  - consistent proxy improvement vs simple/random baseline,
  - no significant degradation on largest benchmarks (ibm17/ibm18).
- Reproducibility:
  - fixed seeds and logged config for each experiment.

## Risk Register and Mitigations

- GNN overfitting to small set patterns:
  - benchmark-wise holdout validation and augmentation.
- GPU memory pressure in multi-start:
  - adaptive batch sizing and candidate chunking.
- Legalization quality collapse:
  - separate objective before vs after legalization and legal-only local repair.
- Schedule overrun from advanced optimizations:
  - v1 excludes custom CUDA; only add after profiler evidence.

## Minimal v1 Scope (Must-Have)

- GNN coarse initialization.
- GPU batched refinement without custom kernels.
- Deterministic legalization with strict legality guarantees.
- Submission-compatible entrypoint and ablation-backed report.

## Stretch Scope (Only If v1 Complete)

- Soft macro co-optimization.
- DREAMPlace-style differentiable refinement extension.
- Optional architecture search for GNN depth/heads.

