"""Re-run one measured group into a new directory, with host paths supplied by the user."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=sorted(d.name for d in (ROOT / "runs").iterdir()))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    record = ROOT / "runs" / args.group
    invocation = json.loads((record / "invocation.json").read_text())
    output = args.output.resolve()
    env = dict(os.environ)
    arm = invocation["arm"]
    for name in ("MODEL_PY","CKPT","KIT","RT","ROBOINF", "ISAAC_SHARED" if arm in "CD" else "ISAAC"):
        if not Path(env[name]).is_absolute() or not Path(env[name]).exists():
            p.error(f"Set {name} to an existing absolute path")
    head = subprocess.check_output(["git", "-C",env["KIT"],"rev-parse","HEAD"],text=True).strip()
    if head != invocation["kit_sha"]:
        p.error(f"Kit checkout must be {invocation['kit_sha']}")
    if subprocess.check_output(["git","-C",env["ROBOINF"],"rev-parse","HEAD"],text=True).strip() != invocation["upstream_sha"]:
        p.error(f"RoboInF checkout must be {invocation['upstream_sha']}")
    env.setdefault("KIT_METADATA", str(Path(env["KIT"]) / "packages/roboscope-kit/src"))
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
               NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false")
    assert len(env["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    output.mkdir(parents=True, exist_ok=False)

    def expand(s):
        s = s.replace(f"$EXPERIMENT/runs/{args.group}/001", str(output))
        for name in ("KIT_METADATA","ISAAC_SHARED","MODEL_PY","ROBOINF","ISAAC","CKPT","KIT","RT"):
            if "$"+name in s:
                s = s.replace("$"+name,env[name])
        return s.replace("$EXPERIMENT",str(ROOT))

    client = json.loads((record/"client.json").read_text())
    with socket.socket() as check:
        check.bind((client["host"],client["port"]))
    (output/"client.json").write_text(json.dumps(client))
    (output/"policy.json").write_text(json.dumps(dict(schema_version=2,cwd=str(output),
        command=[expand(s) for s in invocation["bridge"]])))
    endpoint = [expand(s) for s in invocation["endpoint"]]
    kit = [expand(s) for s in invocation["kit"]]
    monitor = list(invocation["monitor"])
    monitor[monitor.index("-i")+1] = env["CUDA_VISIBLE_DEVICES"]
    with ExitStack() as stack:
        def start(cmd, log, **overrides):
            f = stack.enter_context((output/log).open("xb"))
            proc = subprocess.Popen(cmd,env={**env,**overrides},stdout=f,stderr=subprocess.STDOUT)
            def stop():
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            stack.callback(stop)
            return proc
        start(monitor,"gpu-memory.csv")
        proc = start(endpoint,"model.log",PYTHONPATH=expand(invocation["model_pythonpath"]))
        until = time.monotonic() + 420
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError("Endpoint exited; see model.log")
            try:
                with socket.create_connection((client["host"],client["port"]),0.5):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Endpoint load")
        env.pop("ROBOSCOPE_ROBOINF_JUDGE",None)
        if arm == "A":
            env["ROBOSCOPE_ROBOINF_JUDGE"] = str(Path(env["RT"])/"replay-judge.sh")
        if arm in "CD":
            env["ROBOSCOPE_ROBOINF_SIM_SETTINGS"] = invocation["sim_settings"]
        with (output/"kit.log").open("xb") as stream:
            subprocess.run(kit,env={**env,"ROBOSCOPE_ROBOINF_METHOD":"gr00t",
                           "PYTHONPATH":expand(invocation["kit_pythonpath"])},
                           stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    main()
