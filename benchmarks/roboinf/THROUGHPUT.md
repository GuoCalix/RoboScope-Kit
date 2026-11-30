# RoboInF throughput

Measured on November 29, 2026 on one NVIDIA A100-SXM4-80GB (driver 570.133.20, 72
logical Intel Xeon CPUs at 2.90 GHz), with the simulator and GR00T N1.7 C2C 30K on the
same GPU. Unless noted, K=1/g=1, batch size 1, no MPS and no run cache. Simulator: Python 3.10.20,
SAPIEN 3.0.0b1, torch 2.4.1. Model: Python 3.12.13, torch 2.8.0+cu128, FlashAttention 2.8.3.

The timed case is round 1 `test_random` Place Bottle: 400 actions and 250 passive physics steps.
Every timed run wrote the published prediction bytes and the published judgments.

## Scoring in the rollout

| Measurement | Replay judge (s) | Live scoring (s) | Median change |
| --- | ---: | ---: | ---: |
| Time to the first bound judgment, arms alternated | 173.23, 172.76, 177.37 | 92.48, 91.72, 93.45 | 173.23 → 92.48 |
| Complete scored worker, separate sessions | 179.06, 175.84, 176.24 | 95.77, 91.15, 91.74 | 176.24 → 91.74 |

The first row compares Kit `596b5ba` with `57da197`, whose live arm also ran the replay
judge outside the timer. The second row compares the 0.8.0b100 worker with the worker in
0.8.0b102, in separate sessions on the same GPU. Both rows time one case, so they give
single-episode latency. Throughput against `main` is not measured.

## Where the time went before this change

| Wall time (s), one profiled run | Policy rollout | Public replay |
| --- | ---: | ---: |
| Process body, including imports | 95.25 | 98.07 |
| Construct the simulator episode, with four CuRobo warmups | 54.41 | 56.30 |
| 20 camera and state observations | 16.00 | 15.51 |
| 400 joint actions | 21.31 | 25.70 |
| 20 policy calls | 3.07 | none |

The replay process is the second simulator that live scoring removes.

## Agreement with the replay judge and the published runs

- **Live scoring and replay:** zero TR or JR disagreements over 861 archived `test` cases
  (175 TR, 54 JR), 32 archived `test_random` cases and 8 fresh `test_random` rollouts.
- **Shared GR00T endpoint, K=4/g=1, batch size 1:** all 80 fresh runs (five rounds, eight
  tasks, both domains) matched both published Kit and native records on prediction bytes,
  actions, TR and JR.
- **Batch size 2:** on Place Bottle and Orient Fan in both domains, Kit and native matched
  each other at the same batch size and order. All four differ from the batch-size-1 runs from the
  first action, and `test_random` Place Bottle changes from TR/JR `0/0` to `1/1`. Use batch size 1
  when comparing with the published predictions.

The per-case records, timers, scripts and commands behind these numbers are in the pull request
at [`acafebc`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/acafebc790ceeb9d369ce9a483abf068d43bc39e/benchmarks/roboinf)
(`THROUGHPUT.md`, `SHADOW.md` and `performance/`).
