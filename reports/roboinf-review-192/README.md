# RoboInF throughput review: 192 scored episodes

One A100-SXM4-80GB (GPU 0), driver 570.133.20 (CUDA driver API 12.8), 72 logical
Intel Xeon CPUs at 2.90 GHz, November 30, 2026. SAPIEN 3.0.0b1, simulator Python 3.10.20
and torch 2.4.1; GR00T Python 3.12.13, torch 2.8.0+cu128 and FlashAttention 2.8.3.
Pinned, provisioned simulator, not a new online environment build. No MPS or run cache.

## Audit without a GPU

```sh
python3 verify.py
```

`groups.json` contains one row per episode, including both hash types, action count
and decisions. `runs/` contains the original Kit result, selected manifest, metrics,
completed queue decisions, invocation and logs (host paths replaced with variables).
`predictions/` stores gzip-compressed original prediction bytes, once per SHA-256.
All 192 instances are bound to these bytes by their queue records. The verifier
reconstructs the counts and timers and checks the records against the
[published reference](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/reports/groot-kit-native-review/episodes.jsonl)
(round 1 included verbatim as JSON values in `reference.jsonl`).

`plan.json` gives the actual release order. Three A-B-C-D blocks ran serially
on one GPU; **each arm runs the two 8-task domains serially**, on fresh endpoints.
Sum `phase_timings.evaluation_s` to obtain the wall time for 16 episodes. Compute
16 x 3600 / seconds; take the maximum of the two board-memory peaks (200 ms samples
from just before endpoint load until Kit exit). This time excludes endpoint loading
and Kit preparation; memory includes model and simulator. No historical time is
used as baseline. A and B in repeat 1 were already running when the maintainer
shortened the matrix. Their identical settings, original summaries and times stand.

| Arm | Kit source | Settings |
| --- | --- | --- |
| A | `9e8a60ffb1da433748958496cf1ea72c607c45a3` | native replay; one simulator, one legacy model, batch 1, strict |
| B | `6b624c3c8becf919d52b007f8ee0bdb5eb1c4f54` + `release-order.patch` | same, with live scoring |
| C | `fd0d35e657d0ce1b147712136298872dded0695e` | live, 4 simulators/1 shared model, longest first, gripper-only planner, skip unread front camera, resident engine/renderer, batch 1, strict |
| D | same measured commit as C | same, fast, opportunistic batch limit 2 (not retained in the shipping Kit example) |

Inside the shared model server `measure_endpoint.py` observes successful `get_actions`
calls (including singletons routed from `get_action`). For A and B it observes
`get_action`. The counter is incremented in mapped memory, with no cross-session
barrier or wait. Each `forward-counts.bin` is two little-endian uint64s (1, 2).
The untimed two-reset test in `diagnostic/selected.json` checks the first frame
of the second resident case as well as the three RGB views, joint/EEF states and
the Python/NumPy RNG state. Full C episode agreement is verified separately.

## Re-run a group

Check out the arm's Kit commit from this fork (`fd0d35e` is an ancestor of this
evidence branch). For B only, apply `git -C "$KIT" apply /path/to/release-order.patch`
to restore both the release-order factory and the default worker group preference.
Use the Kit commit's `benchmarks/roboinf/build-runtime.sh` and licensed assets, and the
[model and data release pins](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/reports/groot-kit-native-review/reproduce.md):
checkpoint `8ef7a7426ebdf97c4b1e732a67a9e26e0677fbcd`, dataset
`1893df2369cd9316f4ef56928252ae309d90471d`. Set `RT` to its installed simulator
directory and `ROBOINF=$RT/RoboInF`. A uses `ca694f81088a5b7871a1b7d6cc9ca075d3af87cd`;
B-D use `d9922020e6b32136b759cfe82d1e0e5536a7a0a6`.
Use [Isaac-GR00T setup](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/docs/policies.md):
`ISAAC` is pristine `708617f5716c63fc0a327391492ea2b91977ae90`, and
`ISAAC_SHARED` is the same code with the public `episode-generators.patch` applied.
Point `MODEL_PY` at the provisioned model interpreter, with Kit's dependencies
installed, and `CKPT` at the locally provisioned public checkpoint. Export these
paths as **absolute** paths, plus `KIT`, `CUDA_VISIBLE_DEVICES=0` and, if required
by the host, `VK_ICD_FILENAMES` and `CUDA_HOME`. Optionally set `KIT_METADATA` to
the appropriate installed distribution metadata directory. The selector always
filters the release-verified table **before** scheduling.

```sh
python3 reproduce.py r1-C-test /new/output/r1-C-test
```

Run this separately for each group in order; use `plan.json` for the matrix and
set the corresponding source paths before each group. `runs/*/invocation.json`
contains the exact arguments and `client.json`/`policy.json` provide the wire
configurations. A repeat of D need not give the same pairings or hashes.

## Fixed-observation diagnostic

Using the same shared model environment, outside any timed run:

```sh
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$ROBOINF:$ISAAC_SHARED" "$MODEL_PY" diagnostic/diagnose_batch.py \
  --observation diagnostic/fixed-observation.npz --checkpoint "$CKPT" \
  --endpoint "$ROBOINF/examples/groot/serve.py" --output /tmp/diagnostic.json
```

`diagnostic/diagnostic.json` has the observed noise hashes, effective padding,
decoded action hashes and errors on the first 20 actions over 12 joints (no
grippers). Compare each padding mode against its own singleton. One saved
Place Bottle observation is a diagnostic, not a result about all episodes.
