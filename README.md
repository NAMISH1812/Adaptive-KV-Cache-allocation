# Adaptive KV Cache Allocation

Reproducible artefact for the LLM-serving project **Adaptive KV Cache
Memory Allocation** (vLLM TP=2, Qwen2.5-7B, H100/A100).

This repository contains:

1. **A CPU-runnable block-level simulator** that compares four KV-cache
   allocation strategies under three workloads without needing a GPU.
   This is the core research artefact.
2. **Phase 1 setup scaffolding** (`scripts/install_wsl.sh`,
   `scripts/generate_dataset.py`, `configs/vllm.yaml`) for running the
   real vLLM benchmark on the H100 cluster.
3. **Report and IEEE paper templates** under `report/` and `paper/`.

## Quickstart

```bash
# 1. Run the simulator (no GPU needed).
python -m scripts.run_simulation --out results/sim_results.json

# 2. Generate comparison plots.
python -m scripts.plot_results --in results/sim_results.json \
    --out report/figures/

# 3. Read the report.
$EDITOR report/report.md
```

Outputs land in:

* `results/sim_results.json` – raw per-(allocator, workload) metrics
* `report/figures/*.png`     – bar charts (hit rate, throughput, TTFT,
                                fairness)

## Allocators

| Strategy            | File                          | Summary                                                       |
|---------------------|-------------------------------|---------------------------------------------------------------|
| Unified static      | `kv_alloc/unified_static.py`  | Single pool, no eviction. Upper-bound for cache, lower-bound for fairness under pressure. |
| Prefix sharing      | `kv_alloc/prefix_sharing.py`  | Content-hash dedup + global LRU eviction (vLLM default).       |
| Static budget       | `kv_alloc/static_budget.py`   | Per-user fixed partitions; LRU within user.                   |
| Adaptive LRU (ours) | `kv_alloc/adaptive_lru.py`    | Utility score combining recency, frequency, sharing benefit, and owner starvation. |

See `kv_alloc/` docstrings for the full mathematical definitions.

## Workloads

Defined in `sim/workload.py`:

* `multi_user_chat`  – 8 users × 25 requests, shared 1k-token system prompt
* `long_context_qa`  – 60 long-context (8k) prompts across 4 users, no sharing
* `bursty_mixed`     – 16 users, 60s of traffic with two 3s bursts

## Real vLLM benchmark (Phase 1 setup)

When you have H100/A100 access:

```bash
# 1. One-time WSL setup (on Windows host).
bash scripts/install_wsl.sh

# 2. Generate the 10-prompt benchmark dataset.
python scripts/generate_dataset.py --out datasets/bench10.jsonl

# 3. Launch vLLM with TP=2.
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --max-model-len 16384 \
    --port 8001

# 4. In another shell, drive the benchmark.
python scripts/bench_vllm.py --dataset datasets/bench10.jsonl
```

`scripts/install_wsl.sh` installs CUDA-enabled PyTorch and vLLM 0.6.x
inside the WSL Ubuntu image. `configs/vllm.yaml` captures the
server-side knobs as a checked-in record.

## Repository layout

```
.
├── README.md                       ← you are here
├── kv_alloc/                       ← block-level allocators (CPU)
│   ├── base.py
│   ├── unified_static.py
│   ├── prefix_sharing.py
│   ├── static_budget.py
│   └── adaptive_lru.py             ← novel contribution
├── sim/
│   ├── engine.py                   ← discrete-time simulator
│   └── workload.py                 ← workload generators
├── scripts/
│   ├── run_simulation.py           ← run all (allocator, workload) pairs
│   ├── plot_results.py             ← bar-chart comparison
│   ├── install_wsl.sh              ← Phase 1 WSL bootstrap
│   ├── generate_dataset.py         ← Phase 1 prompt-set builder
│   └── bench_vllm.py               ← Phase 1 vLLM driver
├── configs/
│   └── vllm.yaml                   ← server-side config reference
├── datasets/                       ← ShareGPT/LongBench snapshots (populated at run time)
├── report/
│   ├── report.md                   ← technical-report skeleton
│   └── figures/                    ← PNG outputs from plot_results.py
├── paper/
│   └── paper.tex                   ← IEEE 4-page skeleton
├── results/
│   └── sim_results.json            ← produced by run_simulation.py
└── tests/
    └── test_allocators.py          ← unit tests
```

## Metrics

Captured per allocator:

* **TTFT** – mean and p99, in seconds
* **Throughput** – completed tokens per second
* **Prefix-hit rate** – fraction of blocks served from cache
* **Evictions** – count of blocks forced out
* **Final utilisation** – fraction of pool in use at end-of-run
* **Jain's fairness** – 1.0 = every user completes equally

## Reproducibility

`scripts/run_simulation.py` accepts `--seed`, `--num-blocks`, and
`--num-users`. The bundled default (`num_blocks=4096`, `num_users=8`,
`seed=0`) reproduces the numbers in `results/sim_results.json`.
