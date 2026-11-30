# Reproduce the RoboInF #226 follow-up

This is a joint-action GR00T comparison on an NVIDIA A100-SXM4-80GB, with
one replica and singleton inference. It does not measure multi-GPU scaling.
The comparison uses strict mode with live scoring, no run cache and no CUDA
MPS. Neither arm enables a P2 optimization.

| Component | Pin |
| --- | --- |
| Kit main | [`9c172a8`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/9c172a83750652ce24579f8d65fae4137f089872) |
| Kit-managed GR00T | [`843909d`](https://github.com/GuoCalix/RoboScope-Kit/tree/843909da654c6d9d19c2c085deddf1980885c96b) |
| RoboInF runtime and Kit/native reference | [`d992202`](https://github.com/SJTU-DeepVisionLab/RoboInF/tree/d9922020e6b32136b759cfe82d1e0e5536a7a0a6) |
| Evaluation tables | [`1893df2`](https://huggingface.co/datasets/JGuo666/RoboInF-4K/tree/1893df2369cd9316f4ef56928252ae309d90471d/evaluation) |
| GR00T N1.7 C2C 30K weights | [`8ef7a74`](https://huggingface.co/JGuo666/GR00T-N1.7-RoboInF-C2C-30K/tree/8ef7a7426ebdf97c4b1e732a67a9e26e0677fbcd) |
| Isaac-GR00T | [`708617f`](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) plus RoboInF's episode-generators patch |

See the [original reproduction note](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/reports/groot-kit-native-review/reproduce.md)
for the exact published tensor hashes, separately licensed RoboTwin assets,
and offline backbone preparation. The follow-up uses the same released
checkpoint and frozen round selection. The two checkpoint shards were
checked against the public release:

```text
8f37b5b115bdbe5ecaac9f5caf79a0db8e9c01778608de91f93ef5c50c96cbf9  model-00001-of-00002.safetensors
617fe1d70a9c306d27fb978d275f1c369716aa40066dc1945a69f857ce1d3b6f  model-00002-of-00002.safetensors
```

## Empty-directory build (P0.2)

In a shell with the required system packages and compilers, use the
[runtime instructions on main](https://github.com/MINT-SJTU/RoboScope-Kit/blob/9c172a83750652ce24579f8d65fae4137f089872/benchmarks/roboinf/README.md).
`KIT` is the main checkout, `RT` is a new empty directory, and `ASSETS` and
`TABLES` are absolute paths to the licensed assets and the pinned public
evaluation tables. `KIT_PY` is a supported Python outside the simulator venv,
with the Kit installed at the main revision.

```bash
env -u PIP_EXTRA_INDEX_URL PIP_INDEX_URL=https://pypi.org/simple PIP_CONFIG_FILE=/dev/null \
  PYTHON310=/usr/bin/python3.10 ROBOINF_ASSETS="$ASSETS" ROBOINF_EVALUATION_DIR="$TABLES" \
  bash "$KIT/benchmarks/roboinf/build-runtime.sh" "$RT"

export VK_ICD_FILENAMES="$("$RT/sim-env/bin/python" -c \
  'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("sapien").origin).parent / "vulkan_library/nvidia_icd.json")')"
"$KIT_PY" -m roboscope_kit check roboinf "$RT" --output-dir "$CHECK_OUT"
```

The initial attempt used the machine's package mirror. The official PyPI
and `PIP_FIND_LINKS` retries were superseded because of low download
bandwidth. The next attempt started from an empty directory using PyPI and
`PIP_CONSTRAINT` pointing to local wheel URLs, with the SHA-256 fragments
recorded in `build/validated-wheels.json`. This constrains the file source,
not the package versions. No installed simulator venv was copied or patched.
The rollout tests used a provisioned runtime whose simulator wrapper and
manifest matched main; they are independent of the clean-build result.

## Real-policy rollouts (P0.1 and P1)

Use the appropriate `KIT` revision for each run. `MODEL_PY` is the GR00T
environment's Python, with that Kit revision installed; `CKPT` is the
prepared public checkpoint; `ISAAC` is the patched Isaac-GR00T source;
`REPORT` is this report directory; and `OUT` is a new directory for the run.
Use the same physical GPU for the four P1 runs without concurrent work.
Set `VK_ICD_FILENAMES` as in the build check above, pointing to the SAPIEN
Vulkan ICD in the provisioned runtime.

```bash
export CUDA_VISIBLE_DEVICES=0 TZ=UTC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$KIT/packages/roboscope-kit/src"
unset ROBOSCOPE_ROBOINF_METHOD ROBOSCOPE_ROBOINF_JUDGE ROBOSCOPE_ROBOINF_SIM_SETTINGS
```

For each run, `invocation.json` records the CLI arguments and (when applicable)
the external endpoint command. Substitute the absolute paths above in these
argument arrays and in `policy.template.json`; put the expanded policy file in
`$OUT/policy.json`. For the main runs, set `ROBOSCOPE_ROBOINF_METHOD=gr00t`,
copy the provided `client.json` into `OUT`, and start `endpoint` in a separate
shell with `PYTHONPATH="$ISAAC"`. Wait until the server accepts connections
before starting the CLI, then stop it after the CLI exits. For the managed
runs, do not start a server or set `ROBOSCOPE_ROBOINF_METHOD`.

1. P0: run `stack_blocks/test`, then `stack_blocks/test_random`. The selector
   takes the four rounds' `stack_blocks` cases and `--concurrency 1 --replicas 1`
   keeps them on one simulator per domain. Record actual PIDs by starting
   `python3 -u "$REPORT/observe_rss.py" "$OUT/kit" "$OUT/rss.jsonl" 4`
   before the CLI.
2. P1: run `test-main`, `test-managed`, `test_random-managed`, then
   `test_random-main`. The selector takes the 32 distinct cases per domain,
   with `--concurrency 4 --replicas 1`. Capture board memory with
   `nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200`.
   Read `phase_timings.evaluation_s` from each result, not server startup or
   policy load. Use `inference.replica_vram_bytes` for Kit's per-replica
   estimate; it excludes a separately launched server and is distinct from
   whole-board usage.

## Offline audit

Run `python3 verify_evidence.py --allow-pending-build --summary` using the absolute
script path as needed. The verifier hashes each decompressed prediction and
its action array, checks the score and action count against the completion
records, and compares each result with **both** pinned public paths. It checks
the measured PID order for P0 and reports load-excluded P1 timings without
assuming they meet a performance gate.
