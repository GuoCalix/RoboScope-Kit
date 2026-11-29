"""Run one arm of the two-episode GR00T comparison against a freshly started shared endpoint."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread

BENCH = Path(__file__).resolve().parents[1]
KIT = BENCH.parents[1]
TASKS = ("place_bottle", "place_fan")
TIMEOUT = 180


class Pair:
    """At each of 20 action requests wait for both lanes. Never fall back to a singleton."""

    def __init__(self):
        self.queues = [Queue(maxsize=1) for _ in TASKS]

    def submit(self, lane, observation):
        reply = Future()
        self.queues[lane].put((observation, reply), timeout=TIMEOUT)
        return reply.result(timeout=TIMEOUT)

    def drive(self, episode, predict):
        with ThreadPoolExecutor(max_workers=len(TASKS)) as workers:
            jobs = [workers.submit(episode, i, task) for i, task in enumerate(TASKS)]
            for _ in range(20):
                batch = [q.get(timeout=TIMEOUT) for q in self.queues]
                try:
                    actions = predict([obs for obs, _ in batch])
                    for (_, reply), action in zip(batch, actions, strict=True):
                        reply.set_result(action)
                except Exception as exc:
                    for _, reply in batch:
                        if not reply.done():
                            reply.set_exception(exc)
                    raise
            for job in jobs:
                job.result()


def run_kit(args, pair):
    from roboscope_kit import SessionContext, get_benchmark_spec
    from roboscope_kit.client import PolicyClient
    from roboscope_kit.runtime.benchmarks.roboinf.rollout import run_case
    from roboscope_kit.runtime.benchmarks.roboinf.worker import check_receipt

    rt = args.runtime
    cfg = args.output / "client.json"
    cfg.write_text(json.dumps({"host": "127.0.0.1", "port": args.port, "shared": True}))
    cases = json.loads((BENCH / "review-sample-v1.json").read_bytes())["rounds"][0]
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        socket = str(Path(tmp) / "bridge.sock")
        cmd = [
            sys.executable,
            KIT / "examples/roboinf/policy.py",
            "gr00t",
            "--client-config",
            cfg,
            "--max-batch-size",
            "2",
        ]
        bridge = stack.enter_context(
            subprocess.Popen(cmd, env=dict(os.environ, ROBOSCOPE_INFERENCE_SOCKET=socket))
        )
        stack.callback(bridge.terminate)
        client = stack.enter_context(closing(PolicyClient(socket, timeout_s=300, encoding="msgpack")))
        client.wait_until_ready(300)
        caps = client.load(
            SessionContext(
                "fixed-batch",
                str(args.checkpoint),
                get_benchmark_spec("roboinf", args.domain),
                eval_mode="fast",
            )
        )
        if caps.max_batch_size != 2:
            raise ValueError("Expected a width-two bridge")
        stack.callback(client.unload)

        def episode(i, task):
            with closing(PolicyClient(socket, timeout_s=300, encoding="msgpack")) as control:

                class Lane:
                    reset = control.reset
                    end_episode = control.end_episode

                    def act(self, observation):
                        return pair.submit(i, observation)

                cid = cases[task]
                pred = args.output / f"{task}.jsonl"
                receipt = args.output / f"{task}.json"
                cmd = [
                    "/usr/bin/env",
                    f"PYTHONPATH={rt}/RoboInF",
                    rt / "sim-env/bin/python",
                    rt / "sim_case.py",
                    "--data",
                    rt / "data",
                    "--robotwin",
                    rt / "RoboTwin",
                    "--case",
                    cid,
                    "--domain",
                    args.domain,
                    "--method",
                    "gr00t",
                    "--output",
                    pred,
                    "--shadow-receipt",
                    receipt,
                ]
                steps = run_case(Lane(), list(map(str, cmd)), task)
                digest = hashlib.sha256(pred.read_bytes()).hexdigest()
                check_receipt(json.loads(receipt.read_bytes()), cid, args.domain, digest, task, steps)

        pair.drive(episode, lambda obs: client.act_batch(tuple(obs)))


def run_native(args, pair):
    from gr00t.policy.server_client import PolicyClient, PolicyServer

    # af9d8d5 uses the stock 15 s wire deadline. Only the validation transport's
    # deadline changes, so startup skew cannot force a different batch shape.
    rel = Path("gr00t/policy/server_client.py")
    overlay = args.output / "wire"
    source = (args.native_client / rel).read_bytes()
    old = b"timeout_ms: int = 15000,"
    if source.count(old) != 1:
        raise ValueError("Expected the pinned Isaac-GR00T client")
    (overlay / rel.parent).mkdir(parents=True)
    (overlay / rel).write_bytes(source.replace(old, b"timeout_ms: int = 195000,"))
    env = dict(os.environ, PYTHONPATH=f"{args.native}:{overlay}:{args.native_client}")
    rt = args.runtime

    def episode(i, task):
        class Lane:
            ready = False

            def reset(self, options=None):
                if self.ready or (options is not None and options != {"policy_seed": 0}):
                    raise ValueError("Expected a single seed-zero reset")
                self.ready = True
                return {"policy_seed": 0}

            def get_action(self, observation, options=None):
                if not self.ready:
                    raise ValueError("Action before reset")
                return pair.submit(i, observation), {}

        port = args.port + i + 1

        def relay():
            with PolicyServer(Lane(), port=port, host="127.0.0.1") as server:
                server.run()

        Thread(target=relay, daemon=True).start()
        cfg = args.output / f"{task}-client.json"
        cfg.write_text(json.dumps({"host": "127.0.0.1", "port": port}))
        pred = args.output / f"{task}.jsonl"
        cmd = [
            rt / "sim-env/bin/python",
            BENCH / "run_review.py",
            "native",
            "--round",
            "1",
            "--task",
            task,
            "--",
            "--data",
            rt / "data",
            "--policy",
            "gr00t",
            "--config",
            cfg,
            "--robotwin",
            args.native_twin,
            "--domain",
            args.domain,
            "--policy-seed",
            "0",
            "--output",
            pred,
        ]
        try:
            subprocess.run(cmd, env=env, check=True, timeout=900)
        finally:
            with PolicyClient(host="127.0.0.1", port=port) as ctrl:
                ctrl.kill_server()
        with (args.output / f"{task}.json").open("xb") as receipt:
            subprocess.run([rt / "replay-judge.sh", pred], stdout=receipt, check=True, timeout=900)

    with PolicyClient(host="127.0.0.1", port=args.port) as model, ExitStack() as stack:
        handles = []
        for _ in TASKS:
            ack = model.reset(options={"session_protocol": 1, "policy_seed": 0})
            if ack["policy_seed"] != 0 or ack["episode"] in handles:
                raise ValueError("Invalid shared session acknowledgment")
            handles.append(ack["episode"])
            stack.callback(model.call_endpoint, "end_episode", {"episode": ack["episode"]})
        pair.drive(
            episode,
            lambda obs: model.call_endpoint("get_actions", {"episodes": handles, "observations": obs}),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("kit", "native"))
    parser.add_argument("--domain", required=True, choices=("test", "test_random"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=5555)
    for name in ("native", "native-twin", "native-client"):
        parser.add_argument("--" + name, type=Path, help="Required for the native arm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.arm == "native" and not all((args.native, args.native_twin, args.native_client)):
        parser.error("native requires --native, --native-twin and --native-client")
    args.output.mkdir(parents=True, exist_ok=False)
    (run_kit if args.arm == "kit" else run_native)(args, Pair())


if __name__ == "__main__":
    main()
