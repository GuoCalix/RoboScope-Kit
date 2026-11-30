"""Verify the P0/P1 report offline using only the Python standard library."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


MAIN = "9c172a83750652ce24579f8d65fae4137f089872"
MANAGED = "843909da654c6d9d19c2c085deddf1980885c96b"
DOMAINS = ("test", "test_random")
ARMS = ("main", "managed")


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def references(path):
    refs = {}
    for r in jsonl(path):
        if not 1 <= r["round"] <= 4:
            continue
        key = r["path"], r["domain"], r["case_id"]
        assert key not in refs, key
        refs[key] = r
    assert len(refs) == 128
    return refs


def verify_run(out, refs, rounds, domain, arm):
    is_p0 = arm == "stack"
    managed = arm == "managed"
    tasks = {cid: (task, idx) for idx, row in enumerate(rounds[:4], 1)
             for task, cid in row.items() if not is_p0 or task == "stack_blocks"}
    kit = out / "kit"
    data = read(kit / "result.json")
    assert data["benchmark"]["suite"] == domain and not data["benchmark"]["formal"]
    runtime = data["runtime"]
    assert runtime["concurrency"] == (1 if is_p0 else 4)
    assert runtime["replicas"] == 1 and len(runtime["gpu_devices"]) == 1
    assert data["eval_mode"] == "strict" and not data["active_fast_optimizations"]
    assert data["run_cache"]["mode"] == "off" and not data["cuda_mps"]["enabled"]
    assert data["result"]["state"] == "complete" and data["result"]["completed_items"] == len(tasks)
    rec = data["recovery"]
    assert not rec["worker_failures"] and rec["planned_recycles"] == rec["oom_events"] == 0
    inf = data["inference"]
    vram, = inf["replica_vram_bytes"].values()
    if managed:
        assert vram > 0
        assert inf["execution_contract"]["policy_name"] == "gr00t"
    if not is_p0:
        inv = read(out / "invocation.json")
        assert inv["head"] == (MANAGED if managed else MAIN)
        assert inv["domain"] == domain and inv["arm"] == arm
        policy = out / "policy.template.json"
        command = read(policy if policy.is_file() else out / "policy.json")["command"]
        assert ("--client-config" in command) == bool(inv["endpoint"]) == (not managed)
        if not managed:
            server = inv["endpoint"]
            assert "--shared" in server and server[server.index("--max-batch-size") + 1] == "1"
            assert vram == 0
        capability, = inf["replicas"].values()
        assert capability["max_batch_size"] == 1 and not capability["coalesce_action_requests"]

    rows, workers = {}, {}
    for path in sorted((kit / "queue/completed").glob("item-*.json")):
        item = read(path)
        cid = item["item_id"]
        assert cid not in rows
        task, rnd = tasks[cid]
        assert item["group_id"] == task
        workers[cid] = item["worker_id"]
        rec, = item["records"]
        pred = kit / "predictions" / f"{cid}.jsonl"
        content = pred.read_bytes() if pred.is_file() else gzip.decompress(pred.with_suffix(".jsonl.gz").read_bytes())
        blob = json.loads(content)
        md = rec["metadata"]
        assert blob["domain"] == md["domain"] == domain
        assert blob["case_id"] == cid and blob["task"] == task
        assert blob["policy_seed"] == 0 and blob["action_spec"] == "joint14_absolute"
        assert blob["action_count"] == md["action_count"] == rec["steps"] == len(blob["actions"])
        entry = {
            "round": rnd,
            "case_id": cid,
            "task": task,
            "action_count": rec["steps"],
            "prediction_sha256": digest(content),
            "actions_sha256": digest(json.dumps(blob["actions"], separators=(",", ":"), allow_nan=False).encode()),
            "task_success": md["task_success"],
            "instruction_success": md["instruction_success"],
        }
        assert entry["prediction_sha256"] == md["prediction_sha256"]
        assert type(md["task_success"]) is bool and type(md["instruction_success"]) is bool
        for reference in ("kit", "native"):
            expected = refs[reference, domain, cid]
            assert all(expected[k] == v for k, v in entry.items()), (reference, domain, cid)
        rows[cid] = entry
    assert rows.keys() == tasks.keys()
    assert data["item_timeline"]["worker_id"] == workers
    assert sum(r["action_count"] for r in rows.values()) == data["result"]["total_steps"]
    assert data["record_success"] == {cid: row["task_success"] for cid, row in rows.items()}
    times = data["item_timeline"]["completion_s"]
    assert times.keys() == rows.keys()
    run = {
        "domain": domain,
        "arm": arm,
        "evaluation_s": data["phase_timings"]["evaluation_s"],
        "policy_load_s": data["phase_timings"]["policy_load_s"],
        "replica_vram_bytes": vram,
        "TR": sum(r["task_success"] for r in rows.values()),
        "JR": sum(r["instruction_success"] for r in rows.values()),
        "cases": [rows[k] for k in sorted(rows)],
    }
    if is_p0:
        obs = jsonl(out / "rss.jsonl")
        assert len(obs) == 4 and {r["case_id"] for r in obs} == rows.keys()
        assert len({r["simulator_pid"] for r in obs}) == len({r["worker_pid"] for r in obs}) == 1
        timeline = data["item_timeline"]["completion_s"]
        assert [row["case_id"] for row in obs] == sorted(rows, key=timeline.__getitem__)
        for row in obs:
            assert row["worker_id"] == workers[row["case_id"]]
            assert row["sample_unix_ns"] >= row["completion_mtime_ns"]
            assert row["rss_kib"] > 0
        run["completion_order"] = obs
    else:
        with (out / "gpu.csv").open(newline="") as stream:
            peak = max(int(memory) for _, memory in csv.reader(stream))
        run["board_peak_mib"] = peak
        run["first_completion_s"] = min(times.values())
        run["median_completion_s"] = median(times.values())
        run["worker_finish_s"] = {
            str(w): max(times[cid] for cid in times if workers[cid] == w)
            for w in sorted(set(workers.values()))
        }
        run["steady_steps_per_s"] = data["result"]["steady_steps_per_s"]
    return run


def verify_build(out, *, allow_pending=False):
    first = read(out / "mirror-attempt.json")
    assert first["build_exit"] != 0 and "check_exit" not in first
    attempts = {"mirror": first}
    passed = []
    for name in ("pypi", "cached", "wheelhouse"):
        retry = read(out / f"{name}-attempt.json")
        attempts[name] = retry
        if retry["status"] == "pending":
            assert allow_pending and name == "wheelhouse" and "build_exit" not in retry
            continue
        if retry.get("build_exit") == retry.get("check_exit") == 0:
            report = read(out / f"{name}-self-test.json")
            assert report["benchmark"] == "roboinf"
            assert report["reset_and_render"].keys() == set(DOMAINS)
            assert len(set(report["reset_and_render"].values())) == 1
            passed.append(name)
    return {"attempts": attempts, "passed": bool(passed), "passing_attempts": passed}


def verify(root, *, p0_only=False, allow_pending_build=False):
    refs = references(root / "episodes-reference.jsonl")
    rounds = read(root / "review-sample-v1.json")["rounds"]
    p0 = [verify_run(root / "stack_blocks" / domain, refs, rounds, domain, "stack") for domain in DOMAINS]
    if p0_only:
        return {"stack_blocks": p0, "clean_build": verify_build(root / "build", allow_pending=True)}
    p1 = [verify_run(root / "p1-runs" / f"{domain}-{arm}", refs, rounds, domain, arm)
          for domain in DOMAINS for arm in ARMS]
    timing = {}
    for domain in DOMAINS:
        pair = {r["arm"]: r for r in p1 if r["domain"] == domain}
        assert pair["main"]["cases"] == pair["managed"]["cases"]
        main, managed = (pair[arm]["evaluation_s"] for arm in ARMS)
        timing[domain] = {"main_s": main, "managed_s": managed, "delta_pct": 100 * (managed / main - 1)}
    return {"stack_blocks": p0, "clean_build": verify_build(root / "build", allow_pending=allow_pending_build),
            "managed_groot": p1, "timing": timing}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p0-only", action="store_true")
    parser.add_argument("--allow-pending-build", action="store_true", help="Audit a snapshot taken before P0.2 ended")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    report = verify(Path(__file__).resolve().parent, p0_only=args.p0_only,
                    allow_pending_build=args.allow_pending_build)
    if args.summary:
        summary = {"clean_build_passed": report["clean_build"]["passed"],
                   "stack_cases": sum(len(r["cases"]) for r in report["stack_blocks"])}
        if "managed_groot" in report:
            summary.update(timing=report["timing"], p1_cases=sum(len(r["cases"]) for r in report["managed_groot"]))
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps(report, indent=2))
