# Adaptive KV Cache Allocation: Complete Project Documentation

## Purpose

This document explains the operating-systems problem, the gaps identified in
the supplied OS theory paper, the implemented solution, the code architecture,
the experiment workflow, and the limits of the current evidence.

## Executive status

The repository contains a complete CPU-runnable reference implementation:
four block allocators, a discrete-event simulator, adaptive mixed-precision KV
storage, runtime pressure monitoring, analysis scripts, tests, a vLLM driver,
and report/paper sources. The real two-GPU vLLM experiment is not claimed as
completed because the development machine has no NVIDIA driver or GPU.

## Problem and operating-systems interpretation

Autoregressive transformer decoding repeatedly attends to previous keys and
values. A KV cache avoids recomputing those tensors, but its resident size
grows with sequence length, layer count, and attention width. When GPU memory
is exhausted, data must be evicted or moved to slower memory. This is an OS
resource-management problem: fixed-size KV blocks behave like pages, hashes
behave like content-addressed page identities, and allocation/eviction policies
behave like page replacement and admission control.

The project evaluates both policies:

* block allocation and prefix sharing;
* fairness between users;
* eviction under pressure;
* adaptive precision based on layer importance and runtime pressure.

## Gaps from the OS theory paper and solutions

### Gap 1: uniform precision ignores layer sensitivity

The paper notes that all layers are often assigned the same precision even
though K/V projection layers have different effects on model output.

**Implemented solution:** `GradientLayerProfiler` computes the mean L2 norm of
K/V projection gradients over calibration prompts. `LayerProfile` ranks layers
into importance tiers. The adaptive allocator maps tiers to 2-, 3-, or 4-bit
storage.

### Gap 2: offline allocation cannot react to runtime conditions

The paper identifies that a one-time offline profile remains fixed even when
sequence length, cache growth, or memory pressure changes.

**Implemented solution:** `RuntimeMetricsCollector` samples sequence length,
cache bytes, cache growth per token, attention concentration, and accelerator
occupancy. `MemoryPressureEstimator` combines these signals, applies
hysteresis, and classifies pressure as low, medium, or high.

### Gap 3: runtime policy must change precision safely

The paper proposes changing bit widths while preserving critical content.

**Implemented solution:** `AdaptiveBitAllocator` changes per-layer bit widths
by pressure regime. `AdaptiveKVCache` applies the plan when new tokens are
appended and retains a configurable recent window in full precision. Existing
packed entries are not silently rewritten, which makes plan changes
deterministic and auditable.

### Gap 4: memory savings must be represented correctly

Counting only logical tensor sizes can overstate compression.

**Implemented solution:** group-wise asymmetric affine quantization packs 2-, 3-,
and 4-bit codes and includes scale metadata in storage accounting. Round-trip
tests bound reconstruction error and memory probes distinguish stored bytes from
temporary materialized bytes.

### Not yet addressed

The supplied paper also proposes optimized CUDA kernels and full GPU
evaluation. This repository deliberately labels its PyTorch backend a
correctness reference: it dequantizes before attention and has no fused CUDA
dequantization-attention kernel. Full LongBench/GSM8K scoring, repeated
multi-GPU runs, confidence intervals, and Llama-2/Mistral validation are also
not complete.

## Architecture

The implementation has two complementary layers.

1. `kv_alloc/` is a CPU block allocator simulator. It compares policies under
   controlled workloads.
2. `adaptive_kv_cache/` is the mixed-precision prototype. It profiles model
   layers, monitors runtime state, chooses bit widths, packs tensors, and
   measures storage.

The simulator's lifecycle is submit, allocate, decode, finish, and release.
The quantization prototype's lifecycle is profile, observe, plan, append,
quantize older entries, and materialize for attention.

## Directory and file guide

### `kv_alloc/`

* `base.py`: defines 16-token blocks, stable content hashes, requests, the
  physical KV store, allocator statistics, and the common allocator lifecycle.
* `unified_static.py`: one shared pool with prefix reuse and no eviction.
  Capacity failures become OOM events.
* `prefix_sharing.py`: content-hash reuse with global LRU eviction, analogous
  to a shared page cache.
* `static_budget.py`: fixed per-user partitions with LRU eviction inside each
  user's quota, protecting isolation and fairness.
* `adaptive_lru.py`: utility-scored eviction combining recency, frequency,
  sharing benefit, and owner starvation credit.
* `__init__.py`: public exports for all allocator classes and data types.

### `sim/`

* `engine.py`: discrete-time simulator, request admission, decode progress,
  TTFT estimation, completion accounting, throughput, and fairness metrics.
* `workload.py`: deterministic workload generators for shared-prefix chat,
  long-context QA, and bursty mixed traffic.
* `__init__.py`: package marker.

### `adaptive_kv_cache/`

* `models.py`: typed data models for layer profiles, runtime metrics,
  allocation plans, pressure levels, and plan changes.
* `profiling.py`: gradient-based offline K/V projection sensitivity profiling.
* `runtime_monitor.py`: CUDA or CPU-budget cache monitoring and growth-rate
  sampling.
* `controller.py`: pressure scoring, hysteresis, emergency handling, and
  per-layer 2/3/4-bit plan generation.
* `packing.py`: dense unsigned bit packing and unpacking.
* `torch_backend.py`: PyTorch quantization, dequantization, recent-window
  retention, materialization, and storage accounting.
* `memory_measure.py`: stored/live memory samples and derived savings metrics.
* `runtime_monitor.py`: runtime sampling primitives used by the controller.
* `experiment.py`: experiment orchestration and result persistence.
* `benchmark.py`: command-line benchmark entry point for model runs.
* `decoding.py`: decoding helpers used by benchmark execution.
* `models.py`: shared model/data structures for the adaptive backend.
* `static_controller.py`: fixed baseline policy used for comparison.
* `transformers_adapter.py`: adapter between Hugging Face-style models and
  the project cache/controller interfaces.
* `analyze_perplexity.py`: summarizes perplexity experiments.
* `evaluate_perplexity.py`: evaluates language-model negative log likelihood.
* `evaluate_wikitext.py`: Wikitext-2 evaluation and cache-size reporting.
* `analyze_results.py`: writes comparison summaries, interpretations, and
  report assets.
* `profile_model.py`: model/layer profiling command.
* `run_experiment_matrix.py`: executes configurable experiment matrices.
* `demo.py`: small demonstration of the adaptive workflow.
* `__init__.py`: package marker.

### `scripts/`

* `run_simulation.py`: runs all four allocators on all three workloads and
  writes JSON metrics.
* `plot_results.py`: creates hit-rate, throughput, TTFT, and fairness PNGs.
* `generate_dataset.py`: deterministically creates the ten-prompt JSONL smoke
  dataset from calibration prompts.
* `bench_vllm.py`: sends completion requests to an OpenAI-compatible vLLM
  endpoint and supports simple, ShareGPT, and LongBench record shapes.
* `install_wsl.sh`: prints the reviewed WSL bootstrap commands; it does not
  silently modify the host operating system.
* `__init__.py`: package marker.

### `configs/`

* `vllm.yaml`: records Qwen model selection, tensor parallel size 2, prefix
  caching, context length, GPU utilization target, host, and port.

### `tests/`

The tests cover allocator behavior, controller pressure transitions, bit
packing, quantization round trips, runtime metrics, memory measurement,
profiling discovery, experiment matrices, analysis output, and Wikitext
helpers. The current suite passes all 35 tests.

### `analysis/`

Contains generated CSV/Markdown summaries and comparison charts. These are
interpretation artifacts, not raw model checkpoints.

### `quality/`

Contains JSON outputs for Wikitext/perplexity and high/low-pressure quality
experiments. These support quality regression inspection.

### `results/`

Contains raw simulation and experiment JSON outputs, including per-policy
completion, OOM, latency, throughput, hit-rate, eviction, utilization, and
fairness metrics.

### `report/`

`report.md` is the technical report source. `figures/` contains generated
hit-rate, throughput, TTFT, and fairness plots.

### `paper/`

`paper.tex` is the concise IEEE-style paper source. It summarizes the method,
results, ablation plan, and limitations.

### `datasets/`

Contains the generated `bench10.jsonl` smoke dataset. External ShareGPT and
LongBench snapshots are intentionally not vendored.

### `tmp/`

Contains local intermediate assets such as the workflow image and a temporary
Wikitext parquet file. These are not required for the allocator core.

### Root data files

* `README.md`: quickstart, allocator descriptions, workloads, metrics, and
  vLLM instructions.
* `calibration_prompts.txt`: 45 calibration prompts used to create the
  ten-prompt smoke dataset and suitable for profiling.
* `evaluation_text*.txt`: evaluation text and examples.
* `experiment.json`, `layer_profile.json`, and `perplexity_report.json`:
  recorded experiment/profile outputs.
* `OS theory project.pdf`: source theory paper whose gaps motivate this work.

## Algorithms in detail

### Prefix sharing

Each 16-token range is hashed deterministically. A matching hash increments a
block reference count rather than allocating another physical block. When no
free block remains, the policy evicts the least-recently-used block. This is
good for shared prompts but can evict a block still referenced by a request,
requiring recomputation.

### Static budgets

The physical pool is divided by integer floor division among users. A user
cannot consume another user's partition. This is analogous to reserved memory
quotas: it prevents noisy-neighbor interference but may leave capacity idle.

### Adaptive LRU

For block `b`, the utility is:

`U(b) = wr * recency + wf * frequency + ws * sharing + wu * owner_credit`

The lowest score is evicted. Sharing receives a larger default weight because
evicting a widely shared block can cause more recomputation. Owner credit rises
after OOM and protects starved users.

### Mixed precision

The controller maps importance tiers to bit widths. Low pressure uses 4/3/2
bits for critical/moderate/low layers. Medium pressure uses 3/2/2. High
pressure retains 3 bits only for the most sensitive layer and uses 2 bits for
the rest. A recent token window remains unquantized.

## Running and reproducing

From the project root:

```text
C:\Python313\python.exe -m unittest discover -s tests
C:\Python313\python.exe -m scripts.run_simulation --out results\sim_results.json
C:\Python313\python.exe -m scripts.plot_results --in results\sim_results.json --out report\figures
C:\Python313\python.exe scripts\generate_dataset.py --out datasets\bench10.jsonl
```

For GPU validation on an NVIDIA host:

```text
vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 2 --enable-prefix-caching
C:\Python313\python.exe scripts\bench_vllm.py --dataset datasets\bench10.jsonl --endpoint http://localhost:8001/v1
```

The benchmark driver measures endpoint latency and stores responses; it does
not itself implement a custom vLLM allocator or task scoring.

## Current evidence

The local validation run passed 35 tests. The simulator produced 12 rows
(four allocators times three workloads) and the plotting command regenerated
four figures. Existing quality artifacts show unchanged perplexity in a
low-pressure Wikitext run and a positive perplexity delta in a constrained
reference run. These are useful engineering signals, not statistically
powered claims.

## Limitations and next experiments

The CPU simulator excludes continuous batching, GPU kernel overhead, and
actual attention execution. The PyTorch backend materializes tensors before
attention. The local machine cannot run TP=2 because no NVIDIA driver/GPU is
available. A complete research submission should run multiple seeds on the
target model, record GPU memory and throughput, score LongBench and GSM8K,
compare against KVmix, and compile the IEEE paper with those measurements.
