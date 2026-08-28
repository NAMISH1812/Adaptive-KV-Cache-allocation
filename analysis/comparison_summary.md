# Adaptive KV Cache Experiment Summary

| Experiment | Static KV (bytes) | Adaptive KV (bytes) | Reduction | Static tok/s | Adaptive tok/s | Throughput delta | Token agreement | Final policy |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| high_pressure | 1,108,992 | 1,069,888 | 3.53% | 3.46 | 3.52 | +1.68% | 55.47% | pressure=high; score=0.702; memory_util=99.8% |
| low_pressure | 912,384 | 912,384 | 0.00% | 4.56 | 4.08 | -10.37% | 100.00% | pressure=low; score=0.002; memory_util=0.0% |
