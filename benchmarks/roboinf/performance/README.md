# RoboInF: live scoring and shared GR00T

November 29, 2026. One A100-SXM4-80GB per group, the [released checkpoint, native runner,
weights and case tables](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/e86fa295de1b36e53cd7092d9a415a040494b685/reports/groot-kit-native-review/reproduce.md),
and the [GR00T episode-generator patch](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/e86fa295de1b36e53cd7092d9a415a040494b685/docs/policies.md#serve-multiple-gr00t-episodes-with-one-model).
Real joint actions only. `K` is the number of simulation workers, `g` the number
of policy replicas; batch width counts simultaneous inputs to one model forward.

| Change requested in [#217](https://github.com/MINT-SJTU/RoboScope-Kit/pull/217#issuecomment-7254359843) | What was measured |
| --- | --- |
| 1. Share one GR00T model | K=4/g=1, one seeded generator per episode, width one. All **80** fresh runs matched both versions of each published case (**160** reference rows): prediction bytes, actions, terminal counts, TR and JR. Five rounds, eight tasks and both domains; round 5 repeats round 1. Four workers no longer require four copies of the weights. |
| 2. Score in the rollout | [861 archived clear, 32 archived random and 8 fresh random comparisons](../SHADOW.md): **zero** paired TR/JR disagreements. The public checker runs on the rollout's physics evidence, including reset and the 250 passive steps. On the calibrated 400-action random Place Bottle case, **176.24 s to 91.74 s** median scored-worker latency: **84.50 s saved (47.9%)**. |
| 3. Batch across episodes | Fixed cohorts of two (Place Bottle and Orient Fan, clear and random), seed zero, 20 batched forwards per arm/domain. **4/4** Kit vs released-native predictions were byte-identical, with identical TR/JR at width two. Compared with width one, **all four** predictions differed from the first action; random Place Bottle changed from TR/JR `0/0` to `1/1`. This is parity at the same width and order, not singleton equivalence, a batching speedup, or validation of all fast schedules. |
| 4. Dispatch long tasks first | All ten real eight-task queues put Sort Blocks first and followed descending manifest budget with stable ties. With sharing and live scoring but **without batching**, the groups took **7.18 to 8.76 min** each (median **8.52 min**), or **57.7 episodes/GPU-hour** across 80 runs. No separate old-order or same-K replicated-model control was run: there is no isolated percentage gain for either change. |

The latency runs used K=1/g=1, singleton inference, a fresh model service per
trial, no cache or MPS. The timer is the completed queue record's `elapsed_s`,
not time to the first provisional judgment; it excludes model and Kit startup.
We reused the [three measured release-worker runs](../profile-round1-place-bottle.json)
(179.06, 175.84, 176.24 s). The three live workers took **95.77, 91.15, 91.74 s**
on the same GPU and had the same action hash and judgments. These are separate
measurement sessions, not interleaved trials or a full-suite speedup. The
[original profile](../THROUGHPUT.md) attributes most time to simulator setup,
rendering and action execution, not inference.

## Which mode should I use?

Use the shipped manifest for ordinary `fast` evaluation. Sharing and batching
are separate: sharing permits overlapping simulations, while the bridge's
default width of **one** does not combine model inputs. Select `--eval-mode
strict` and width one to compare against published singleton predictions.
For batching, configure both GR00T and the bridge with `--max-batch-size 2`.
The fast scheduler can combine overlapping requests, not guarantee a fixed
cohort. The 80-case fidelity run was explicitly strict; the width-two Kit
comparison used fast with fixed cohorts.

The paired comparisons support omitting routine replay on this pinned benchmark.
Both modes still **run the checker** and refuse missing or invalid receipts.
For extra evidence, use [standalone replay and evidence export](../README.md#profiling)
on the saved prediction: its samples come from a new simulation, not the
original rollout. An offline re-score needs neither a GPU nor the policy.

## Verify without a GPU

The [singleton rows](records/shared-singleton.jsonl) can be checked against the
published Kit and native references. [Batched receipts](records/batch-pairs.json)
link to the gzip-compressed exact prediction bytes (one copy per matching
pair). [Group timers and queue order](records/groups.json) and [worker
timers](records/latency.json) provide the denominators above.

One additional Place Bottle run omitted `--eval-mode` with the new manifest:
the result recorded `fast`, no active coalescing at width one. Its live receipt,
independent replay and offline re-score agreed. The [three judgments](records/default-fast-audit.json)
and [31,483 replay samples](records/replay-evidence.json.gz) are included so a reviewer
can decompress the evidence and run `python -m roboinf_benchmark.checker evidence.json --judgment`.

```sh
P="$KIT/benchmarks/roboinf/performance"
python3 "$P/verify.py" "$RT/RoboInF/reports/groot-kit-native-review/episodes.jsonl"
```

## Reproduce

Use the [original environment and native CLI pins](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/e86fa295de1b36e53cd7092d9a415a040494b685/reports/groot-kit-native-review/reproduce.md)
and build the Kit runtime from this PR. The experiments used provisioned
environments; they do not constitute a new clean dependency-build test.
For the mixed-task groups start a fresh `--shared --max-batch-size 1` server
and use a `{"host":"127.0.0.1","port":5555,"shared":true}` Kit client.
Run once per (round 1 through 5, domain `test` or `test_random`):

```sh
export ROBOSCOPE_ROBOINF_METHOD=gr00t
"$KIT_PY" "$KIT/benchmarks/roboinf/run_review.py" kit --round "$ROUND" -- \
  --benchmark roboinf --suite "$DOMAIN" --benchmark-manifest "$RT/benchmark-manifest.json" \
  --checkpoint-source "$CKPT" --policy-config "$POLICY_CONFIG" --output-dir "$OUT" \
  --eval-mode strict --concurrency 4 --replicas 1 --run-cache off
```

For the fixed-width comparison, start a fresh patched model server with
`--shared --max-batch-size 2 --seed 0 --port 5555` **before each arm**.
Reserve the two adjacent loopback ports for native relay lanes. Set
`NATIVE` to the released `af9d8d5` checkout, `NATIVE_TWIN` to `266f3aa`
with assets, `NATIVE_CLIENT` to the Isaac wire-client import root for the
simulator interpreter (namespace `gr00t/`, not the model venv), and `ISAAC`
to the patched model checkout. Use the same GPU for simulation and model.

```sh
export PYTHONPATH="$KIT/packages/roboscope-kit/src:$RT/RoboInF:$ISAAC"
# Run each arm with a freshly started model, for DOMAIN=test and test_random.
"$MODEL_PY" "$P/fixed_batch.py" kit --domain "$DOMAIN" --runtime "$RT" \
  --checkpoint "$CKPT" --output "$OUT/$DOMAIN/kit"
"$MODEL_PY" "$P/fixed_batch.py" native --domain "$DOMAIN" --runtime "$RT" \
  --checkpoint "$CKPT" --output "$OUT/$DOMAIN/native" --native "$NATIVE" \
  --native-twin "$NATIVE_TWIN" --native-client "$NATIVE_CLIENT"
python3 "$P/verify.py" "$RT/RoboInF/reports/groot-kit-native-review/episodes.jsonl" --rerun "$OUT"
```

The validation harness enforces batch membership on **both** paths, independent
of simulator arrival order. The released CLI gets one relay per case; its
argumentless reset means the historical default seed zero. A test-only
copy of the wire client extends its receive/send deadline for a slow peer;
no seed, simulator, action, or checker rule is changed. The native path is
judged by independent replay **only as the comparison arm**. For the random
pair the original Kit predictions were retained when a test relay rejected
the native runner's empty reset options; only that missing native arm was
run again.
