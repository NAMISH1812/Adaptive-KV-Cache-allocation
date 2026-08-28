# Experimental Findings

## Low-pressure behavior

For 1 low-pressure run(s), adaptive allocation produced storage reductions of 0.00% and greedy-token agreement of 100.00%. This is expected: the adaptive policy preserves the offline high-precision allocation when memory pressure is low.

## Constrained-memory behavior

Across 1 medium/high-pressure run(s), adaptive allocation reduced packed KV-cache storage by an average of 3.53% relative to the static baseline. The measured throughput change was +1.68%, while greedy-token agreement was 55.47%.

The token-agreement value is an output-stability proxy, not task accuracy. A lower value means quantization changed the greedy decoding path; it does not by itself establish that the response is less correct. Report accuracy/perplexity on LongBench, GSM8K, or Wikitext-2 before making an accuracy claim.

## Limitation of this reference benchmark

The current cache is a correctness reference: packed K/V blocks are materialized before attention. Therefore, packed-storage savings do not yet represent end-to-end GPU-memory savings or a production throughput result. A fused CUDA dequantization-attention kernel is required for that claim.
