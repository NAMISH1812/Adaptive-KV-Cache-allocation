"""Discrete-time KV-cache simulator.

The simulator is intentionally tiny: a single ``now`` clock advances in
configurable steps. At each step the engine:

    1. Drains the arrival queue (Poisson process).
    2. Allocates KV blocks for each newly-submitted request.
    3. Advances every in-flight request one token at a time.
    4. Releases blocks for finished requests.

There is no real model — token "generation" is a fixed per-token delay.
The point of the simulator is to compare *allocator* behaviour under
identical load, not to benchmark GPU kernels.
"""

from sim.workload import Workload, WorkloadRequest
from sim.engine import Simulator, SimConfig, SimResult

__all__ = ["Workload", "WorkloadRequest", "Simulator", "SimConfig", "SimResult"]
