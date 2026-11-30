# RoboInF empty-directory install

This report covers item 2 of [Kit #226](https://github.com/MINT-SJTU/RoboScope-Kit/issues/226#issuecomment-7275032813).
The unchanged builder at Kit [`9c172a8`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/9c172a83750652ce24579f8d65fae4137f089872)
finished from an empty directory (exit 0), but the check failed (exit 1)
before reset/render: SAPIEN 3.0.0b1 imports `pkg_resources`, which is absent
from setuptools 84.0.0. See [the failure receipt](stock-main-failure.json).

The separate [correction candidate](https://github.com/GuoCalix/RoboScope-Kit/commit/751e2614b1954862174f06b5c70eb33698816835)
pins `setuptools==80.10.2` in the simulator environment.
The build and `roboscope check roboinf` both exited 0. Both `test` and
`test_random` reset and rendered case `000c5ac02dccd3517e366d08`.
[`installation.json`](installation.json) records the two exits, source
hashes, and per-domain results. This is not a pass on unmodified `main`,
a real-policy rollout, or a validation of the asset-download path.

The maintainers' [#232](https://github.com/MINT-SJTU/RoboScope-Kit/pull/232)
fixes the same dependency issue with setuptools 80.9.0 and reports a
separate clean build and self-test. That is a different revision and
was not used for this run.

## Reproduce

Use the [runtime prerequisites](https://github.com/MINT-SJTU/RoboScope-Kit/blob/9c172a83750652ce24579f8d65fae4137f089872/benchmarks/roboinf/README.md#build-and-self-test):
Linux x86_64, Python 3.10 for the simulator, C++ and CUDA compilers, an
NVIDIA Vulkan driver, and the separately licensed and expanded RoboTwin
assets. This run used Python 3.10.12, CUDA 12.9, and an A100-SXM4-80GB
with driver 570.133.20. The installer fetches cuRobo and RoboInF at the
commits pinned in `build-runtime.sh`.

`KIT` points to the correction checkout above. `RT` and `CHECK_OUT` are fresh
paths. `ASSETS` points to the expanded assets, and `TABLES` contains
`test-cases.jsonl` and `test-scenes.jsonl` from the
[pinned public dataset revision](https://huggingface.co/datasets/JGuo666/RoboInF-4K/tree/1893df2369cd9316f4ef56928252ae309d90471d/evaluation).
`KIT_PY` points to a separate supported Python with Kit installed at the
specified commit; the CLI used the wheel built from that commit under
Python 3.12.13 outside the simulator venv.

For this run, `WHEELS` held the distributions in
[`package-sources.json`](package-sources.json). Each file from the
download cache or Aliyun mirror was checked against the corresponding
official PyPI SHA-256 before installation. This supplied the pinned packages
without reusing a simulator venv or changing the committed pins.
`PIP_NO_INDEX` disables index resolution; the explicit hashed TOPPRA URL
in `requirements-sim.txt` still downloads directly from PyPI.

```bash
export CUDA_VISIBLE_DEVICES=2
export CUDA_HOME=/usr/local/cuda-12.9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

env -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL -u PIP_CONSTRAINT \
  PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null PIP_FIND_LINKS="$WHEELS" \
  PATH="$RT/sim-env/bin:$PATH" MAX_JOBS=6 \
  PYTHON310=/usr/bin/python3.10 ROBOINF_ASSETS="$ASSETS" ROBOINF_EVALUATION_DIR="$TABLES" \
  bash "$KIT/benchmarks/roboinf/build-runtime.sh" "$RT"

export VK_ICD_FILENAMES="$("$RT/sim-env/bin/python" -c \
  'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("sapien").origin).parent / "vulkan_library/nvidia_icd.json")')"
"$KIT_PY" -m roboscope_kit check roboinf "$RT" --output-dir "$CHECK_OUT"
```

Choose an available GPU instead of `2` on another machine. The build and
check must both return zero, and `self-test.json` must report reset and
render for both `test` and `test_random`.
