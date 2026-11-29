"""Time one real rollout to its first bound judgment; always audit by independent replay.

This is a single-worker diagnostic, not a Kit evaluation or a source of formal scores.
It expects a fresh Kit policy bridge at --policy-socket and a ready model endpoint.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from contextlib import closing
from pathlib import Path

from roboscope_kit import (
    SessionContext,
    get_benchmark_spec,
    negotiate_policy_action_contract,
)
from roboscope_kit.client import PolicyClient
from roboscope_kit.runtime.benchmarks.roboinf.rollout import run_case
from roboscope_kit.runtime.benchmarks.roboinf.worker import check_shadow


def measure(args):
    rt = args.runtime.resolve()
    out = args.output.resolve()
    out.mkdir(exist_ok=False, parents=True)
    pred = out / "prediction.jsonl"
    shadow = out / "shadow.json"
    case = "442513135eb12ff5e7cef319"
    task, domain = "place_bottle", "test_random"
    expected = "29527a095420a8b22b25ad0f199c282b149b1e2cbd8d439ddb11d3edf414ef31"
    cmd = [
        str(rt / "sim-env/bin/python"),
        str(rt / "sim_case.py"),
        "--case",
        case,
        "--domain",
        domain,
        "--method",
        "gr00t",
        "--data",
        str(rt / "data"),
        "--robotwin",
        str(rt / "RoboTwin"),
        "--output",
        str(pred),
        "--action-spec",
        "joint14_absolute",
    ]
    if args.arm == "live":
        cmd += ["--shadow-receipt", str(shadow)]
    os.environ["PYTHONPATH"] = str(rt / "RoboInF")  # Native simulator child only.
    spec = get_benchmark_spec("roboinf", domain)
    with closing(PolicyClient(args.policy_socket, timeout_s=300, encoding="msgpack")) as client:
        client.wait_until_ready(300)
        capabilities = client.load(
            SessionContext("timing", str(args.checkpoint), spec, eval_mode="strict")
        )
        try:
            negotiate_policy_action_contract(spec, capabilities, eval_mode="strict")
            start = time.monotonic()
            steps = run_case(client, cmd, task)
            digest = hashlib.sha256(pred.read_bytes()).hexdigest()
            if steps != 400 or digest != expected:
                raise ValueError("Executed prediction differs from the frozen case")
            if args.arm == "live":
                live = json.loads(shadow.read_bytes())
                decision = {k: live[k] for k in ("task_success", "instruction_success")}
                bound = dict(
                    decision, case_id=case, domain=domain, prediction_sha256=digest
                )
                check_shadow(live, bound, task, steps)
                first_s = time.monotonic() - start
            replay_start = time.monotonic()
            replay = json.loads(
                subprocess.check_output([str(rt / "replay-judge.sh"), str(pred)])
            )
            if (replay["case_id"], replay["domain"], replay["prediction_sha256"]) != (
                case,
                domain,
                digest,
            ) or any(
                type(replay[k]) is not bool
                for k in ("task_success", "instruction_success")
            ):
                raise ValueError("Unbound or invalid independent replay judgment")
            if args.arm == "replay":
                first_s = time.monotonic() - start
            else:
                check_shadow(live, replay, task, steps)
            total_s = time.monotonic() - start
            replay_s = time.monotonic() - replay_start
        finally:
            client.unload()
    return {
        "formal": False,
        "arm": args.arm,
        **replay,
        "actions": steps,
        "time_to_judgment_s": first_s,
        "independent_replay_s": replay_s,
        "total_including_audit_s": total_s,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=("replay", "live"))
    for name in ("runtime", "checkpoint", "policy-socket", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    result = measure(args)
    (args.output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
