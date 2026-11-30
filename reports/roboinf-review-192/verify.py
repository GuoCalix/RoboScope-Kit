"""Offline evidence audit. Run with Python 3.10+; no Kit install, GPU or credentials."""
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import struct

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    groups = read(ROOT / "groups.json")
    plan = read(ROOT / "plan.json")
    cases = {cid: task for task, cid in plan["cases"]}
    assert len(cases) == len(set(cases.values())) == 8
    refs = {}
    for line in (ROOT / "reference.jsonl").read_bytes().splitlines():
        ref = json.loads(line)
        key = ref["path"], ref["domain"], ref["case_id"]
        assert key not in refs and ref["round"] == 1
        refs[key] = ref
    assert len(refs) == 32
    by_trial = {}
    assert len(groups) == 24
    for g in groups:
        arm, r, suite = (g[k] for k in ("arm", "replicate", "suite"))
        trial = (arm, r, suite)
        assert trial not in by_trial and len(g["rows"]) == len(cases)
        by_trial[trial] = g
        run = ROOT / "runs" / f"r{r}-{arm}-{suite}"
        result = read(run / "result.json")
        assert result["result"]["state"] == "complete" and result["result"]["completed_items"] == 8
        assert result["phase_timings"]["evaluation_s"] == g["evaluation_s"]
        assert result["runtime"]["concurrency"] == (1 if arm in "AB" else 4)
        assert result["runtime"]["replicas"] == 1 and result["runtime"]["gpu_devices"] == ["0"]
        assert result["eval_mode"] == ("fast" if arm == "D" else "strict")
        assert [i["item_id"] for i in read(run / "manifest.json")["items"]] == g["planned_order"]
        assert set(cases) == set(g["planned_order"]) == {x["case_id"] for x in g["rows"]}
        records = {}
        for p in run.glob("item-*.json"):
            item = read(p)
            rec, = item["records"]
            assert item["item_id"] not in records
            records[item["item_id"]] = rec
        assert set(records) == set(cases)
        for x in g["rows"]:
            cid = x["case_id"]
            rec = records[cid]
            data = gzip.decompress((ROOT / "predictions" / (x["prediction_sha256"] + ".jsonl.gz")).read_bytes())
            assert digest(data) == rec["metadata"]["prediction_sha256"] == x["prediction_sha256"]
            pred = json.loads(data)
            assert pred["case_id"] == cid and pred["domain"] == suite and cases[cid] == x["task"] == pred["task"]
            assert pred["policy_seed"] == 0 and pred["action_spec"] == "joint14_absolute"
            assert len(pred["actions"]) == pred["action_count"] == rec["steps"] == x["action_count"]
            assert digest(json.dumps(pred["actions"], separators=(",",":"), allow_nan=False).encode()) == x["actions_sha256"]
            for flag in ("task_success","instruction_success"):
                assert type(x[flag]) is bool and x[flag] is rec["metadata"][flag]
            fields = [k for k in x if k != "differs_from_strict"]
            expected = refs["native",suite,cid]
            assert all(expected[k] == refs["kit",suite,cid][k] for k in fields)
            diffs = {k for k in fields if expected[k] != x[k]}
            assert diffs == set(x["differs_from_strict"]) and (arm == "D" or not diffs)
        one,two = struct.unpack("<QQ",(run / "forward-counts.bin").read_bytes())
        assert [one,two] == [g["forward_histogram"][k] for k in ("1","2")]
        assert one+2*two == sum(math.ceil(x["action_count"]/20) for x in g["rows"])
        assert arm == "D" or not two
        samples = [int(v.split(",")[-1]) for v in gzip.decompress((run/"gpu-memory.csv.gz").read_bytes()).decode().splitlines()
                   if v.split(",")[-1].strip().isdigit()]
        assert max(samples) == g["gpu_peak_mib"] and len(samples) == g["gpu_samples"]
    assert sum(len(g["rows"]) for g in groups) == 192
    for arm in "ABCD":
        times = []
        for r in (1,2,3):
            pair = [by_trial[arm,r,s] for s in ("test","test_random")]
            t = sum(g["evaluation_s"] for g in pair)
            times.append(t)
            hist = [sum(g["forward_histogram"][k] for g in pair) for k in ("1","2")]
            changes = [sum(k in x["differs_from_strict"] for g in pair for x in g["rows"])
                       for k in ("prediction_sha256","task_success","instruction_success")]
            print(f"{arm}{r}: {t:.2f}s, {57600/t:.2f} ep/h, {max(g['gpu_peak_mib'] for g in pair)} MiB;",
                  f"forward [1,2]={hist}; changed [hash,TR,JR]={changes}")
        print(f"Median {arm}: {statistics.median(times):.2f}s")
    for a,b in itertools.combinations((1,2,3),2):
        def rows(r):
            return {(s,x["case_id"]): x for s in ("test","test_random") for x in by_trial["D",r,s]["rows"]}
        x,y = rows(a),rows(b)
        print(f"D{a} vs D{b}:", {k:sum(x[i][k]!=y[i][k] for i in x) for k in
                                  ("prediction_sha256","task_success","instruction_success")})
    print("PASS: 192 scored rollouts in 24 groups, 32 public reference rows")


if __name__ == "__main__":
    main()
