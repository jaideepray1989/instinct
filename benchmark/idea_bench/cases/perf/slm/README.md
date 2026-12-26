# Performance · Small language models (SLM)

[All cases](../../README.md) › [Performance](../README.md) · 17 cases

| Case ID | Question | Metric |
|---|---|---|
| `p03-cpu-speculative-decoding` | [How can speculative decoding run faster on eight CPU threads?](p03-cpu-speculative-decoding.md) | tokens/s |
| `p07-nanogpt-speedrun` | [How can NanoGPT reach its target validation loss faster on eight H100 GPUs?](p07-nanogpt-speedrun.md) | seconds to target |
| `p10-rollout-kv-pressure` | [How can long reinforcement learning rollouts stay fast as the KV cache fills?](p10-rollout-kv-pressure.md) | tokens/s/GPU |
| `p11-activation-swapping` | [How can GPT-2 XL train faster with half the memory needed for activations?](p11-activation-swapping.md) | % of unlimited-memory throughput |
| `slm-p01` | [How can eight H100s train a causal decoder faster on 64K-token sequences?](slm-p01.md) | measured training throughput (thousand original input tokens per second) |
| `slm-p02` | [How can one H100 train a two-pass decoder with a shared core faster?](slm-p02.md) | single-H100 training throughput (thousand input tokens/s) |
| `slm-p03` | [Which sequence mixer trains a 350M decoder fastest on four GH200s?](slm-p03.md) | training throughput as a percentage of the fastest measured run in the sweep |
| `slm-p04` | [How can a phone decode faster at 4K context while meeting a quality floor?](slm-p04.md) | measured phone CPU decode rate at the 4K context setting (generated tokens/s) |
| `slm-p05` | [How can a ternary model process a 512-token prompt faster on an M1 Pro?](slm-p05.md) | measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions |
| `slm-p06` | [How can a four-pass decoder commit more tokens per second on a Snapdragon?](slm-p06.md) | measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K |
| `slm-p07` | [How can a 1.7B assistant decode faster without changing its greedy output?](slm-p07.md) | mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks |
| `slm-p08` | [How should a speculative decoder allocate its 64 draft tree nodes?](slm-p08.md) | measured decoding throughput in output tokens per second |
| `slm-p09` | [How can a hybrid decoder process a 512K-token prompt faster on an H200?](slm-p09.md) | whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt |
| `slm-p10` | [Which paged KV cache policy improves throughput for 64 long generations?](slm-p10.md) | aggregate input-plus-output throughput (tokens/s), rounded as reported |
| `slm-p11` | [Which weight format speeds up decoding while preserving tool-use quality?](slm-p11.md) | mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context |
| `slm-p12` | [How can pruning about 20% of a decoder’s weights cut GPU latency?](slm-p12.md) | median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps |
| `slm-p13` | [How can faster math rollouts raise training throughput per GPU?](slm-p13.md) | End-to-end training throughput (tokens/s/GPU) |
