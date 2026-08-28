"""Run all four allocators against all three workloads.

Usage::

    python -m scripts.run_simulation --out results/sim_results.json

Produces a JSON file the plotting script consumes.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from sim.engine import SimConfig, Simulator, build_allocator
from sim.workload import (
    Workload,
    bursty_mixed,
    long_context_qa,
    multi_user_chat,
)

WORKLOAD_BUILDERS = {
    "multi_user_chat": multi_user_chat,
    "long_context_qa": long_context_qa,
    "bursty_mixed": bursty_mixed,
}

ALLOCATORS = ["unified_static", "prefix_sharing", "static_budget", "adaptive_lru"]


def jains_index(per_user: Dict[int, int]) -> float:
    """Jain's fairness index over completed-request counts.

    Returns 1.0 for perfectly fair (every user completes the same number),
    ~1/N for perfectly unfair (only one user completes anything).
    """
    vals = list(per_user.values())
    if not vals:
        return 0.0
    n = len(vals)
    s = sum(vals)
    s2 = sum(v * v for v in vals)
    if s2 == 0:
        return 0.0
    return (s * s) / (n * s2)


def run_all(out_path: str, config: SimConfig) -> List[dict]:
    sim = Simulator(config)
    results: List[dict] = []
    for wname, builder in WORKLOAD_BUILDERS.items():
        workload = builder()
        for aname in ALLOCATORS:
            allocator = build_allocator(aname, config)
            res = sim.run(workload, allocator, workload_name=wname)
            results.append(
                {
                    "allocator": res.allocator_name,
                    "workload": res.workload_name,
                    "duration": res.duration,
                    "completed": res.completed,
                    "oom_events": res.oom_events,
                    "mean_ttft": res.mean_ttft,
                    "p99_ttft": res.p99_ttft,
                    "throughput": res.throughput,
                    "hit_rate": res.hit_rate,
                    "evictions": res.evictions,
                    "final_utilization": res.final_utilization,
                    "jains_fairness": jains_index(res.per_user_completed),
                    "per_user_completed": res.per_user_completed,
                }
            )
            print(
                f"[{wname:>16s}] {aname:>16s}  "
                f"done={res.completed:>4d} oom={res.oom_events:>3d}  "
                f"ttft={res.mean_ttft*1000:>6.2f}ms  "
                f"thr={res.throughput:>7.1f} tok/s  "
                f"hit={res.hit_rate:>5.2%}  "
                f"fair={jains_index(res.per_user_completed):.3f}"
            )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {len(results)} result rows to {out_path}")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/sim_results.json")
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--num-users", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = SimConfig(
        num_blocks=args.num_blocks,
        num_users=args.num_users,
        seed=args.seed,
    )
    run_all(args.out, cfg)


if __name__ == "__main__":
    main()
