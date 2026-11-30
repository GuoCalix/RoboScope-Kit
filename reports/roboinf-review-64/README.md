# RoboInF: 64 scored rollouts on the final PR head

[Review request](https://github.com/MINT-SJTU/RoboScope-Kit/pull/227#pullrequestreview-6108467968)
| [Per-episode hashes, judgments and simulator order](episodes.tsv)
| [GPU and RSS plots (PDF)](memory.pdf)
| [Offline verifier](verify.py)

One uninterrupted evaluation per domain on Kit [`e1cd6d1`](https://github.com/GuoCalix/RoboScope-Kit/commit/e1cd6d176015944a35aaf5c5ffa68313b04bc0eb).
Each used the 32 distinct cases in the union of published rounds 1-4, four workers,
one shared GR00T N1.7 C2C 30K model, seed 0, and the default `strict` mode (no CLI override).
The public checker scored each rollout live; no replay or result cache was used.

| Domain | Scored | TR | JR | Disagreements vs Kit / native | Cases per simulator | Actual singleton forwards | Peak board MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `test` | 32 | 8 | 3 | 0 / 0 | 8, 8, 8, 8 | 920 | 21,672 |
| `test_random` | 32 | 7 | 6 | 0 / 0 | 7, 8, 8, 9 | 920 | 21,640 |

A disagreement means a difference in **any** of: SHA-256 of the complete prediction bytes,
action hash, action count, TR or JR. The verifier recomputes both hashes from the published
prediction files and compares them to each public reference independently. TR/JR above
are **case counts**, not full-suite scores. No worker failures, OOMs or recycles were recorded.

## Resident simulators

The [task-order table](episodes.tsv) groups each simulator PID's records by completion order
(`position`); it also lists the worker PID, task, case ID, VmRSS in KiB, UTC time and
nearest board sample. All eight first cases were `stack_blocks` under longest-first dispatch.
The remaining seven tasks ran in reused simulators (56 episodes). This run therefore **does
not** exercise `stack_blocks` after another case.

- **Host memory:** after the first case, VmRSS was 2,986-2,999 MiB across processes.
  It did not stay flat from launch. All eight PIDs reached their highest *completion*
  RSS at case 6 (at most 3,333 MiB); none exceeded that high-water mark at cases 7-9.
  Final readings were 140-307 MiB above each PID's first reading, but 3-150 MiB below its
  peak (rounded). These samples are compatible with a rising initial working set and
  subsequent fluctuations. They do not identify the allocator or measure within-case RSS.
- **GPU:** `nvidia-smi` sampled the whole A100-SXM4-80GB approximately every 200 ms,
  including the model, all four simulators, and startup. The raw traces contain
  [4,207 clear samples](runs/test/board.csv) and [4,264 random samples](runs/test_random/board.csv).
  In each domain the median was 21,448 MiB in **both** halves of the interval from the
  last worker's first completion to the first worker's final completion. The later
  peaks in the table are real; this is not a claim of constant GPU memory.
- **Measurement boundary:** the [RSS observer](observe_rss.py) watches the atomic Kit
  queue-completion rename, then reads `/proc/<simulator-pid>/status:VmRSS` on the worker's
  `--serve-fd` child, not the parent process. [Clear](runs/test/rss.jsonl) and
  [random](runs/test_random/rss.jsonl) contain one measurement per case.
  The traces show no continued increase past case 6 at the sampled boundaries. We did
  not introduce recycling on this evidence; 7-9 cases per PID cannot establish
  a memory bound for a full domain (~215 cases per PID).

## Verify without a GPU

```sh
python3 verify.py
python3 verify.py --tsv /tmp/roboinf-64-recomputed.tsv  # choose a new file
diff episodes.tsv /tmp/roboinf-64-recomputed.tsv
```

The byte-identical inputs are the
[Kit round selection](https://github.com/GuoCalix/RoboScope-Kit/blob/e1cd6d176015944a35aaf5c5ffa68313b04bc0eb/benchmarks/roboinf/review-sample-v1.json)
and [published Kit/native records](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/reports/groot-kit-native-review/episodes.jsonl).
`verify.py` checks their SHA-256 before use. `runs/<domain>/` contains the invocation,
forward counters, queue and Kit results, compressed original predictions and timestamped
memory records. Host paths in invocation and result metadata are redacted.
`python3 plot_memory.py` regenerates the PDF and the GPU half-window medians (requires Matplotlib).

## Run the two evaluations

Use the [tested Kit checkout](https://github.com/GuoCalix/RoboScope-Kit/tree/e1cd6d176015944a35aaf5c5ffa68313b04bc0eb)
and its [simulator instructions](https://github.com/GuoCalix/RoboScope-Kit/blob/e1cd6d176015944a35aaf5c5ffa68313b04bc0eb/benchmarks/roboinf/README.md).
The measurement used an already provisioned simulator with those head files, not a clean dependency build.
Provision the [pinned checkpoint](https://huggingface.co/JGuo666/GR00T-N1.7-RoboInF-C2C-30K/tree/8ef7a7426ebdf97c4b1e732a67a9e26e0677fbcd)
and Cosmos snapshot per the [checkpoint layout](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/reports/groot-kit-native-review/reproduce.md),
then apply the [shared-session Isaac-GR00T patch](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/docs/policies.md#serve-multiple-gr00t-episodes-with-one-model).
On Linux, with one idle A100 and the model environment able to import the tested Kit:

```sh
export KIT=/absolute/path/to/tested-kit RT=/absolute/path/to/provisioned-runtime
export MODEL_PY=/absolute/path/to/model-env/bin/python CKPT=/absolute/path/to/checkpoint
export ISAAC_SHARED=/absolute/path/to/patched-Isaac-GR00T
# Wheel metadata for the tested Kit version; if installed in MODEL_PY, its site-packages:
export KIT_METADATA=$("$MODEL_PY" -c 'from importlib.metadata import distribution; print(distribution("roboscope-kit").locate_file(""))')
export CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES=/absolute/path/to/nvidia-icd.json
export OUTPUT=/absolute/path/to/new-run/runs
python3 run_domains.py
python3 verify.py --root "$(dirname "$OUTPUT")"
```

The runner starts its own shared server per domain and refuses existing output directories.
`select_four_rounds.py` changes only the membership of the Kit factory's case list, not its
dispatch order. This is a residency/correctness check, not a new timing comparison; the
[192-rollout A-D measurement](../roboinf-review-192/README.md) is unchanged.
