# Performance · Mixture of experts (MoE)

[All cases](../../README.md) › [Performance](../README.md) · 7 cases

| Case ID | Question | Metric |
|---|---|---|
| `p04-rl-trainer-offload` | [How can an expert model train faster on long trajectories with CPU offloading?](p04-rl-trainer-offload.md) | tokens/s/GPU |
| `p05-single-user-decode-speed` | [What speeds up single-user decoding in a sparse mixture of experts?](p05-single-user-decode-speed.md) | decode tokens/s |
| `p06-speculative-decode-bubbles` | [How can a coding assistant reduce idle time between speculative decoding steps?](p06-speculative-decode-bubbles.md) | end-to-end tokens/s at batch size 1 |
| `p09-moe-offload-one-gpu` | [How can a single GPU decode faster when some experts must run on the CPU?](p09-moe-offload-one-gpu.md) | decode tokens/s |
| `p13-node-failure-recovery` | [How can a 256-GPU training job resume sooner after a node fails?](p13-node-failure-recovery.md) | seconds to first step |
| `p15-all-reduce-suspect` | [What should be fixed first when all-reduce dominates an eight-GPU prefill trace?](p15-all-reduce-suspect.md) | cumulative time of the slowest rank (s) |
| `p18-agent-serving-disaggregated` | [How can separate prefill and decode servers handle more coding agent requests?](p18-agent-serving-disaggregated.md) | requests/s |
