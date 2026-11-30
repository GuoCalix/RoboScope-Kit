"""Run the final-head residency check once per domain on the same board."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
HEAD = "e1cd6d176015944a35aaf5c5ffa68313b04bc0eb"
UPSTREAM = "d9922020e6b32136b759cfe82d1e0e5536a7a0a6"


def write(path, data):
    with path.open("x") as file:
        print(json.dumps(data, indent=2), file=file)


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def run(domain, port):
    output = Path(os.environ["OUTPUT"]).resolve() / domain
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", TZ="UTC",
               NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false")
    for name in ("ROBOSCOPE_ROBOINF_JUDGE", "ROBOSCOPE_ROBOINF_SIM_SETTINGS"):
        env.pop(name, None)
    kit, rt, model_py, ckpt, isaac = (Path(env[v]) for v in ("KIT", "RT", "MODEL_PY", "CKPT", "ISAAC_SHARED"))
    upstream = (rt / "RoboInF").resolve()
    assert git(kit, "rev-parse", "HEAD") == HEAD and not git(kit, "status", "--porcelain", "-uno")
    assert git(upstream, "rev-parse", "HEAD") == UPSTREAM and not git(upstream, "status", "--porcelain", "-uno")
    for f in ("sim_case.py", "shadow.py", "joint_runtime.py", "benchmark-manifest.json"):
        assert (rt/f).read_bytes() == (kit/"benchmarks/roboinf"/f).read_bytes()
    assert "eval_mode" not in json.loads((rt/"benchmark-manifest.json").read_bytes())["defaults"]
    src = os.pathsep.join([str(kit/"packages/roboscope-kit/src"), env["KIT_METADATA"]])
    host = "127.0.0.1"
    gpu = env["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal()
    with socket.socket() as probe:
        probe.bind((host, port))
    write(output/"client.json", dict(host=host, port=port, shared=True))
    bridge = ["/usr/bin/env", f"PYTHONPATH={src}:{upstream}:{isaac}", model_py,
              kit/"examples/roboinf/policy.py", "gr00t", "--client-config", output/"client.json"]
    write(output/"policy.json", dict(schema_version=2, cwd=str(output), command=list(map(str, bridge))))
    endpoint = [model_py, "-u", HERE/"measure_endpoint.py", upstream/"examples/groot/serve.py",
                output/"forward-counts.bin", "--checkpoint", ckpt, "--port", str(port),
                "--seed", "0", "--shared", "--max-batch-size", "1"]
    cli = [model_py, "-u", HERE/"select_four_rounds.py", kit/"benchmarks/roboinf/review-sample-v1.json",
           "--benchmark", "roboinf", "--suite", domain, "--checkpoint-source", ckpt,
           "--benchmark-manifest", rt/"benchmark-manifest.json", "--policy-config", output/"policy.json",
           "--output-dir", output/"kit", "--concurrency", "4", "--replicas", "1", "--run-cache", "off"]
    monitor = ["nvidia-smi", "-i", gpu, "--query-gpu=timestamp,memory.used", "--format=csv,noheader,nounits",
               "-lms", "200"]
    observer = [sys.executable, "-u", HERE/"observe_rss.py", output/"kit", output/"rss.jsonl", "32"]
    write(output/"invocation.json", dict(kit_head=HEAD, upstream_head=UPSTREAM, domain=domain, gpu=gpu,
          endpoint=list(map(str, endpoint)), kit=list(map(str, cli)), monitor=monitor, observer=list(map(str, observer))))
    with ExitStack() as stack:
        def start(cmd, logfile, **overrides):
            stream = stack.enter_context((output/logfile).open("xb"))
            proc = subprocess.Popen(cmd, env=dict(env, **overrides), stdout=stream, stderr=subprocess.STDOUT)
            def stop():
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            stack.callback(stop)
            return proc

        board = start(monitor, "board.csv")
        server = start(endpoint, "model.log", PYTHONPATH=str(isaac))
        deadline = time.monotonic() + 450
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"{domain}: model exited; see model.log")
            try:
                with socket.create_connection((host, port), 0.5):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Model load")
        rss = start(observer, "observer.log")
        print(f"Starting {domain} at {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
        proc = start(cli, "kit.log", PYTHONPATH=src, ROBOSCOPE_ROBOINF_METHOD="gr00t")
        if proc.wait(timeout=5400):
            raise RuntimeError(f"{domain}: Kit exited; see kit.log and kit/workers")
        if rss.wait(timeout=5) or board.poll() is not None:
            raise RuntimeError(f"{domain}: monitoring failed")
    print(f"Finished {domain}", flush=True)


if __name__ == "__main__":
    for suite, port in (("test", 29667), ("test_random", 29668)):
        run(suite, port)
    write(Path(os.environ["OUTPUT"])/"rollouts-finished.json",
          {"domains": ["test", "test_random"], "kit_head": HEAD})
