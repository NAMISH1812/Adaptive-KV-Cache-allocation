# Perplexity Comparison

| Experiment | Static PPL | Adaptive PPL | PPL delta | KV reduction | Final policy |
|---|---:|---:|---:|---:|---|
| high_pressure_ppl | 666.610 | 735.654 | +10.36% | 8.56% | pressure=high; score=0.706; memory_util=100.0% |
| low_pressure_ppl | 666.610 | 666.610 | +0.00% | 0.00% | pressure=low; score=0.006; memory_util=0.0% |

A positive PPL delta means adaptive quantization increased perplexity (worse language-model likelihood); a negative delta means it decreased. Draw conclusions only from representative held-out data and multiple runs.
