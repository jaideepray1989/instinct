# A15 validation findings

All six tasks improved over their independent first-round winner. Trial 4 led on Instruments. It partially reversed candidate frequency normalization before combining pair counts and reviewer overlap. Trial 6 led on Music. It emphasized forward and recent transitions. Trial 5 gave more weight to shared reviewers and strong text matches, but it fell short of the prior winner on every task.

| Task | Prior trial | Prior NDCG@10 | Best new trial | New NDCG@10 | Change |
|---|---:|---:|---:|---:|---:|
| instruments/gr | 1 | 0.060634 | 4 | 0.062773 | +0.002139 |
| instruments/slm | 3 | 0.060101 | 4 | 0.063061 | +0.002960 |
| instruments/dnn | 3 | 0.058271 | 4 | 0.062659 | +0.004388 |
| music/gr | 2 | 0.104616 | 6 | 0.105186 | +0.000570 |
| music/slm | 3 | 0.102781 | 6 | 0.104344 | +0.001563 |
| music/dnn | 3 | 0.102449 | 6 | 0.104833 | +0.002384 |

Each trial changed several weights together. The comparison supports the full combinations on validation and cannot isolate any one feature's contribution. Test performance remains unknown.
