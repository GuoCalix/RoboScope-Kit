"""Drive the shadow rollout with one archived policy trajectory, without inference."""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from roboinf_benchmark.contracts import JOINT, ActionChunk, PolicyDescription
from roboinf_benchmark.robotwin import environment_factory
from roboinf_benchmark.suite import load_suite
from shadow import run_with_recorder


def measure(raw, data, robotwin):
    record = json.loads(raw)
    scenes, cases = load_suite(data, record["domain"], verify_release=True)
    case = cases[record["case_id"]]
    actions = ActionChunk(np.asarray(record["actions"]), record["action_spec"]).checked(
        JOINT.name
    )

    class SavedPolicy:
        def describe(self):
            return PolicyDescription(record["policy"], JOINT.name)

        def reset(self, ctx):
            if (
                ctx.instruction != case["instruction"]
                or ctx.seed != record["policy_seed"]
            ):
                raise ValueError("Archived episode context differs")

        def predict(self, obs):
            return ActionChunk(
                actions[obs.action_step : obs.action_step + 20], JOINT.name
            )

    row, receipt = run_with_recorder(
        case,
        scenes[case["task"], case["scene_id"]],
        record["domain"],
        environment_factory(robotwin),
        SavedPolicy(),
        seed=record["policy_seed"],
    )
    executed = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if executed != raw:
        raise ValueError("Executed prediction differs from archived bytes")
    return {**receipt, "prediction_sha256": hashlib.sha256(executed).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "robotwin"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("prediction", type=Path)
    args = p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result = measure(args.prediction.read_bytes(), args.data, args.robotwin)
    print(json.dumps(result, allow_nan=False))
