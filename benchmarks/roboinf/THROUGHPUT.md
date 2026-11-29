# Timing a scored GR00T episode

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
