# Timing a scored GR00T episode

This is the **0.8.0b100 replay-based baseline**. For the live worker and measured
changes, see [the follow-up comparison](performance/README.md).

Follow-up to [#226](https://github.com/MINT-SJTU/RoboScope-Kit/issues/226).
The question is where time goes **from dispatching a case to obtaining its
verified TR/JR receipt**. Policy-only timing omits the second simulator and
is not comparable to a scored run.

## Workload

Use the [published checkpoint, model stack and client configuration](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d1ba22c3ead3bd0818ae3add3f857f08178f8e9c/reports/groot-kit-native-review/reproduce.md)
and the `596b5ba` Kit release (0.8.0b100). Round 1 `test_random` Place Bottle
is case `442513135eb12ff5e7cef319`: 400 joint actions plus 250 passive physics
steps. Both a profiled run and a timing run must use real inference and the
public replay judge. Use a new output directory for each invocation.

```sh
export ROBOSCOPE_ROBOINF_METHOD=gr00t ROBOSCOPE_ROBOINF_JUDGE="$RT/replay-judge.sh"
"$KIT_PY" "$KIT/benchmarks/roboinf/run_review.py" kit --round 1 --task place_bottle -- \
  --benchmark roboinf --suite test_random --benchmark-manifest "$RT/benchmark-manifest.json" \
  --checkpoint-source "$CKPT" --policy-config "$POLICY_CONFIG" --output-dir "$OUT" \
  --eval-mode strict --concurrency 1 --replicas 1 --run-cache off
```

Use the per-record `elapsed_s` in `queue/completed/*.json` for scored-worker
latency. It includes rollout and replay subprocess startup, scene construction
and teardown but excludes model server startup, concurrency search and Kit
initialization. Do not compare profiled wall time against unprofiled wall
time as a speedup. Check the prediction SHA-256 against the
[reference records](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/fd4b824dd19ab5a8c1cf3f5a00a76578e0ce445e/reports/groot-kit-native-review/episodes.jsonl).

## Profile: November 29, 2026

One NVIDIA A100-SXM4-80GB, driver 570.133.20; 72 visible Intel Xeon logical
CPUs at 2.90 GHz. Both simulator and model used the same GPU. No MPS or
autotuning; OMP, OpenBLAS and MKL each limited to one thread. Simulator:
Python 3.10.20, SAPIEN 3.0.0b1, torch 2.4.1. Model: GR00T N1.7 C2C 30K SFT,
Python 3.12.13, torch 2.8.0+cu128, FlashAttention 2.8.3. Each run started a
fresh model server; its load time is outside the worker timer.

### Scored worker, without instrumentation

| Repeat | Worker elapsed (s) | Prediction written to queue completion (s) |
| --- | ---: | ---: |
| 1 | 179.06 | 89.78 |
| 2 | 175.84 | 90.95 |
| 3 | 176.24 | 92.64 |

Median: **176.24 s** (range 175.84 to 179.06), or 2.27 policy actions per
scored-worker second for this 400-action case. The last column uses the
prediction and completed queue file modification times: 50 to 53% of worker
time elapsed after the prediction was written. This interval includes teardown
and Kit bookkeeping; it is not a direct timer around the judge.

All three repeats and the diagnostic run below finished the case exactly once.
The 400 actions, prediction SHA-256
`29527a095420a8b22b25ad0f199c282b149b1e2cbd8d439ddb11d3edf414ef31`,
and both judgments (TR=false, JR=false) matched the published reference.
This is a reproducible timing case, not a test of positive judgments.
See the [individual timings, outcomes and function counters](profile-round1-place-bottle.json).

### Where the worker time goes

| Diagnostic wall time (s) | Policy rollout | Public replay |
| --- | ---: | ---: |
| Profiled process body, including imports | 95.25 | 98.07 |
| Construct simulator episode, including task imports | 54.41 | 56.30 |
| Observe (20 RGB/state observations) | 16.00 | 15.51 |
| Execute 400 joint actions | 21.31 | 25.70 |
| Synchronous policy calls (20) | 3.07 | none |
| Settle for 250 passive physics steps | 0.024 | 0.053 |

The profiled **complete worker** took 197.47 s; the two process-body timers do
not include all interpreter startup/shutdown, IPC and worker bookkeeping.
Rows below the process totals are selected inclusive calls, not additional
time. Three details determine what to try next:

- **Setup:** CuRobo `MotionGen.warmup` ran four times in each simulator,
  consuming 23.30 s during rollout and 26.67 s during replay. These times
  are **inside** construction. Joint-action execution still needs MPLib TOPP
  (800 calls on each path); do not conflate that with CuRobo warmup.
- **Rendering and physics:** camera `update_picture` accounted for 15.72 /
  15.28 s of observation. The step clock advanced 31,482 times on each path.
  On replay, 31,483 contact captures including the initial sample took
  4.25 s, mostly **inside** action execution. Once the evidence was collected,
  `judgment_record` validated and scored it in 0.15 s. Most replay time is
  spent reconstructing the evidence, not applying the scoring predicates.
- **Policy:** synchronous `get_action` measured **inside the model server**
  took 2.82 s in total. This is included in the 3.07 s simulator-to-policy
  time, which also covers image serialization, transport and the adapters.
  These are host wall times for returned actions, not GPU kernel timings.

### Reproduce the breakdown

For diagnostic timing only, instrument both subprocess entrypoints, not just
the Kit CLI. A worker-only Nsight capture of the policy RPC window would not
time the separately launched replay or the external model service. Create a
scratch manifest directory; do not edit the installed runtime. Example:

```sh
# RT is the installed runtime; D is a new absolute path without existing files.
mkdir "$D"
for name in RoboInF RoboTwin data sim-env; do ln -s "$RT/$name" "$D/$name"; done
cp "$RT/benchmark-manifest.json" "$D/"
cp "$RT/sim_case.py" "$D/original_sim_case.py"
cat > "$D/sim_case.py" <<'PY'
import cProfile
import runpy
from pathlib import Path
root = Path(__file__).resolve().parent
with cProfile.Profile() as profile:
    runpy.run_path(str(root / "original_sim_case.py"), run_name="__main__")
profile.dump_stats(str(root / "rollout.prof"))
PY
cat > "$D/replay-judge.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/RoboInF"
exec "$root/sim-env/bin/python" -m cProfile -o "$root/replay.prof" \
  -m roboinf_benchmark.checker.replay --data "$root/data" --robotwin "$root/RoboTwin" "$@"
SH
chmod +x "$D/replay-judge.sh"
```

Rerun the command above with `RT="$D"` (including the judge export) and a new
`OUT`. Read the two profiles with `python -m pstats` (`sort cumulative`, then
`stats`). To measure the **model** part of RPC in that run, wrap the released
`RoboInFEndpoint.get_action` with `time.perf_counter()` from entry to return;
keep one duration per call and do not change reset, inputs, weights or seed.
Use the stock launcher, public judge and uninstrumented endpoint for ordinary
repeats. Binary profiles contain machine-local paths; the accompanying
records report selected function counters, per-call model times, worker
terminals and completion events instead.

## Optimization order and acceptance

1. **Single-episode latency: record in the rollout.** First put the same
   upstream task recorder on the rollout physics clock in shadow mode. Capture
   sample zero, every physics step and all 250 passive steps. Do not expose
   evidence to the policy. Bind the decision to case, domain, protocol and
   the executed prediction hash. Keep independent replay as the reference.
   Compare all 861 historical clear action files without reinference, and all
   eight tasks on the frozen random sample. Require zero per-case TR/JR
   disagreements, equal terminal steps, no missing or duplicate cases, and
   no action changes on fresh policy rollouts. Show same-machine A/B before
   recommending any default switch. Even if replay is removed, recording
   is not free.
2. **Initialization:** test constructing/warming CuRobo on first actual use
   for the joint-only path, retaining MPLib TOPP, seeds and scene initialization.
   Land simulator changes upstream and update the Kit builder pin. Check reset
   observations, actions and both judgments against the original runtime.
   This overlaps with eliminating replay; the potential savings do not add.
3. **Multi-episode throughput:** one GR00T model serving independent episode
   sessions, with a generator per episode used by the sampler rather than
   resetting global torch RNG. Test interleaved resets, cancellation and
   episode cleanup. At batch size one, compare actions to serial execution;
   then measure K=1/2/4 on the same GPU, including peak memory. Report
   improvements at fixed K/g separately from larger feasible concurrency.
   Try cross-episode batching only afterwards; changed numerics need a fresh
   Kit/native comparison. Test longest-task-first scheduling on a mixed-task
   workload, not a one-case shard.

This diagnostic is one task, domain, checkpoint, GPU and concurrency. It
does not establish full-suite throughput, a speedup, or that initialization
work can be removed safely. The [maintainer's independent RTX 4090D measurements](https://github.com/MINT-SJTU/RoboScope-Kit/pull/217#issuecomment-7254359843)
also attributed about half of scored latency to replay. They are supporting
evidence, not an A/B on this machine. In particular, a K=1 RoboInF timing
is not comparable to a many-worker RoboTwin/StarVLA suite time.

The [shadow recorder follow-up](SHADOW.md) tests the first proposal against independent replay.
