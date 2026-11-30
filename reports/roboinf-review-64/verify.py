"""Audit raw runs or the portable evidence directory, using only the standard library."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct

ROOT = Path(__file__).resolve().parent
HEAD = "e1cd6d176015944a35aaf5c5ffa68313b04bc0eb"
UPSTREAM = "d9922020e6b32136b759cfe82d1e0e5536a7a0a6"


def raw(p):
    return p.read_bytes() if p.is_file() else gzip.decompress(Path(str(p)+".gz").read_bytes())


def rows(p):
    return list(map(json.loads, raw(p).splitlines()))


def read(p):
    return json.loads(raw(p))


def digest(data):
    return sha256(data).hexdigest()


def verify(root, sample, reference):
    assert digest(raw(sample)) == "c14c8af4adc5312c555ed7389e6f1113b0b6f2747cc97294ae6814d7a36a7c70"
    assert digest(raw(reference)) == "a9296612b2b6001798962bb15062f5f28ae2e9e8f403e72492806500ba9dc16d"
    cases = {cid:(i,task) for i,r in enumerate(read(sample)["rounds"][:4], 1) for task,cid in r.items()}
    assert len(cases) == 32
    ref = {(r["path"], r["domain"], r["case_id"]): r for r in rows(reference) if r["round"] <= 4}
    assert len(ref) == 128
    episodes, result = [], {}
    for domain in ("test", "test_random"):
        run = root/"runs"/domain
        kit = run/"kit"
        inv = read(run/"invocation.json")
        assert inv["kit_head"] == HEAD and inv["upstream_head"] == UPSTREAM and "--eval-mode" not in inv["kit"]
        res = read(kit/"result.json")
        assert res["result"]["state"] == "complete" and res["result"]["completed_items"] == 32
        assert res["eval_mode"] == "strict" and not res["active_fast_optimizations"]
        assert res["runtime"]["concurrency"] == 4 and res["runtime"]["replicas"] == 1
        recovery = res["recovery"]
        assert not recovery["worker_failures"] and recovery["oom_events"] == recovery["planned_recycles"] == 0
        assert recovery["initial_workers_per_gpu"] == recovery["final_workers_per_gpu"] == {"0": 4}
        assert not list(kit.glob("errors.jsonl"))
        ids = set(cases)
        assert {r["item_id"] for r in read(kit/"manifest.json")["items"]} == ids
        recs = [read(p) for p in (kit/"queue/completed").glob("item-*.json")]
        assert len(recs) == 32 and {r["item_id"] for r in recs} == ids
        obs = rows(run/"rss.jsonl")
        assert len(obs) == 32 and {r["case_id"] for r in obs} == ids
        board = [(datetime.strptime(t.strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp(),
                  int(v.strip())) for t,v in csv.reader(raw(run/"board.csv").decode().splitlines())]
        assert len(board) > 100 and all(a[0] <= b[0] for a,b in zip(board, board[1:]))
        pids = defaultdict(list)
        records = {r["item_id"]:r for r in recs}
        for sample_rss in obs:
            cid = sample_rss["case_id"]
            r = records[cid]
            rec, = r["records"]
            md = rec["metadata"]
            pred_bytes = raw(kit/"predictions"/(cid+".jsonl"))
            pred = json.loads(pred_bytes)
            assert cid == rec["record_id"] == md["case_id"] == pred["case_id"]
            assert domain == md["domain"] == pred["domain"] and pred["policy_seed"] == 0
            assert pred["action_spec"] == "joint14_absolute"
            which_round, task = cases[cid]
            assert task == r["group_id"] == md["task"] == pred["task"] == sample_rss["task"]
            assert rec["steps"] == md["action_count"] == pred["action_count"] == len(pred["actions"]) > 0
            assert digest(pred_bytes) == md["prediction_sha256"]
            assert rec["success"] is md["task_success"]
            assert md["passive_steps"] == 250 and md["physics_steps"] + 1 == md["samples"]
            row = dict(round=which_round, domain=domain, case_id=cid, task=task, action_count=rec["steps"],
                       prediction_sha256=digest(pred_bytes), actions_sha256=digest(json.dumps(pred["actions"],
                       separators=(",", ":"), allow_nan=False).encode()),
                       task_success=md["task_success"], instruction_success=md["instruction_success"])
            assert all(type(row[k]) is bool for k in ("task_success", "instruction_success"))
            for source in ("kit", "native"):
                diffs = [k for k,v in row.items() if v != ref[source, domain, cid][k]]
                assert not diffs, (domain, cid, source, diffs)
            pid, worker = sample_rss["simulator_pid"], sample_rss["worker_id"]
            assert worker == r["worker_id"] == res["item_timeline"]["worker_id"][cid]
            assert sample_rss["rss_kib"] > 0
            t = sample_rss["sample_unix_ns"]/1e9
            bt, memory = min(board, key=lambda point:abs(point[0]-t))
            assert abs(bt-t) < 2, (domain,cid,bt,t)
            pids[pid].append(dict(**row, **{k:v for k,v in sample_rss.items() if k not in row},
                                  position=len(pids[pid])+1, board_mib_nearest=memory))
        assert len(pids) == 4 and {rs[0]["worker_id"] for rs in pids.values()} == set(range(4))
        assert all(len({(r["worker_id"],r["worker_pid"]) for r in rs}) == 1 for rs in pids.values())
        assert all(all(a["sample_unix_ns"] < b["sample_unix_ns"] for a,b in zip(rs,rs[1:])) for rs in pids.values())
        for rs in pids.values():
            assert [r["case_id"] for r in rs] == sorted(
                (r["case_id"] for r in rs), key=res["item_timeline"]["completion_s"].__getitem__
            )
        one, two = struct.unpack("<QQ", raw(run/"forward-counts.bin"))
        assert two == 0 and one == sum((r["records"][0]["steps"]+19)//20 for r in recs)
        domain_rows = [r for rs in pids.values() for r in rs]
        episodes.extend(domain_rows)
        result[domain] = dict(TR=sum(r["task_success"] for r in domain_rows),
                              JR=sum(r["instruction_success"] for r in domain_rows), singleton_forwards=one,
                              board_samples=len(board), peak_board_mib=max(v for _,v in board),
                              rss_by_sim_kib={pid:[r["rss_kib"] for r in rs] for pid,rs in pids.items()},
                              median_board_at_completion_mib=median(r["board_mib_nearest"] for r in domain_rows))
    return result, episodes


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--sample", type=Path, default=ROOT/"review-sample-v1.json")
    ap.add_argument("--reference", type=Path, default=ROOT/"episodes-reference.jsonl")
    ap.add_argument("--tsv", type=Path, help="Write a new table with both comparisons and the observed task order")
    args = ap.parse_args()
    summary, episodes = verify(args.root, args.sample, args.reference)
    if args.tsv:
        with args.tsv.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(episodes)
    print(json.dumps(summary, indent=2))
    print("PASS: both domains, 64/64 scored episodes against both pinned reference paths.")
