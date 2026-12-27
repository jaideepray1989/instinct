# Performance · Small language models (SLM)

[All cases](../../README.md) › [Performance](../README.md) · 4 cases

| Case ID | Question | Metric |
|---|---|---|
| `p03-cpu-speculative-decoding` | [How can speculative decoding run faster on eight CPU threads?](p03-cpu-speculative-decoding.md) | tokens/s |
| `p07-nanogpt-speedrun` | [How can NanoGPT reach its target validation loss faster on eight H100 GPUs?](p07-nanogpt-speedrun.md) | seconds to target |
| `p10-rollout-kv-pressure` | [How can long reinforcement learning rollouts stay fast as the KV cache fills?](p10-rollout-kv-pressure.md) | tokens/s/GPU |
| `p11-activation-swapping` | [How can GPT-2 XL train faster with half the memory needed for activations?](p11-activation-swapping.md) | % of unlimited-memory throughput |
