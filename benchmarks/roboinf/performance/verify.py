"""Verify the shared-policy comparison offline against the released 160 reference rows."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify(reference, records, rerun=None):
    rounds = json.loads((HERE.parent / "review-sample-v1.json").read_bytes())["rounds"]
    domains = ("test", "test_random")
    expected = {
        (n, domain, task, case)
        for n, row in enumerate(rounds, 1)
        for domain in domains
        for task, case in row.items()
    }

    def key(row):
        return row["round"], row["domain"], row["task"], row["case_id"]

    rows = lines(records / "shared-singleton.jsonl")
    refs = lines(reference)
    require(len(rows) == len(expected) == 80 and {key(r) for r in rows} == expected, "Singleton coverage")
    require(
        len(refs) == 160
        and {(key(r), r["path"]) for r in refs} == {(k, arm) for k in expected for arm in ("kit", "native")},
        "Reference coverage",
    )
    by_key = {key(r): r for r in rows}
    for r in refs:
        require(all(r[k] == v for k, v in by_key[key(r)].items()), f"Reference mismatch: {key(r)}")

    pairs = json.loads((records / "batch-pairs.json").read_bytes())
    tasks = ("place_bottle", "place_fan")
    require(
        len(pairs) == 4
        and {(r["task"], r["domain"]) for r in pairs}
        == {(task, domain) for task in tasks for domain in domains},
        "Batch coverage",
    )
    for r in pairs:
        task, domain, cid = r["task"], r["domain"], r["case_id"]
        raw = gzip.decompress((records / r["prediction"]).read_bytes())
        pred = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        require(
            (pred["case_id"], pred["task"], pred["domain"], pred["policy_seed"])
            == (rounds[0][task], task, domain, 0),
            "Batched prediction identity",
        )
        require(
            cid == pred["case_id"]
            and pred["action_count"] == len(pred["actions"]) == 400
            and (r["batch_width"], r["calls_per_path"]) == (2, 20),
            "Batched action count",
        )
        require(r["prediction_sha256"] == digest, "Batched prediction hash")
        singleton = by_key[1, domain, task, cid]
        require(
            r["matches_singleton_prediction"] == (digest == singleton["prediction_sha256"])
            and (r["singleton_TR"], r["singleton_JR"])
            == (singleton["task_success"], singleton["instruction_success"]),
            "Batch vs singleton",
        )
        for arm in ("kit", "native"):
            receipt = r[arm]
            if rerun:
                dest = rerun / domain / arm
                require((dest / f"{task}.jsonl").read_bytes() == raw, "Rerun action mismatch")
                receipt = json.loads((dest / f"{task}.json").read_bytes())
            for k in ("case_id", "domain", "prediction_sha256", "task_success", "instruction_success"):
                require(receipt[k] == r[k], f"{domain}/{task}/{arm}: {k}")

    groups = json.loads((records / "groups.json").read_bytes())
    require(
        len(groups) == 10
        and {(g["round"], g["domain"]) for g in groups} == {(n, d) for n in range(1, 6) for d in domains},
        "Throughput coverage",
    )
    budgets = json.loads((HERE.parent / "benchmark-manifest.json").read_bytes())["benchmark_protocols"][
        "roboinf"
    ]["task_budgets"]
    for g in groups:
        order = sorted(rounds[g["round"] - 1], key=lambda t: -budgets[t])
        require(g["completed_items"] == 8 and g["ordered_tasks"] == order, "Queue order")
    elapsed = sum(g["elapsed_s"] for g in groups)
    timings = json.loads((records / "latency.json").read_bytes())
    baseline = json.loads((HERE.parent / "profile-round1-place-bottle.json").read_bytes())
    require(
        timings["replay_worker_s"]
        == [r["worker_record"]["elapsed_s"] for r in baseline["runs"] if r["label"].startswith("baseline")],
        "Baseline latency",
    )
    require(len(timings["live"]) == 3, "Live repeats")
    bottle = by_key[1, "test_random", "place_bottle", rounds[0]["place_bottle"]]
    audit = json.loads((records / "default-fast-audit.json").read_bytes())
    evidence = gzip.decompress((records / "replay-evidence.json.gz").read_bytes())
    require(audit["eval_mode"] == "fast" and not audit["active_fast_optimizations"], "Default mode")
    require(hashlib.sha256(evidence).hexdigest() == audit["evidence_sha256"], "Evidence digest")
    require(len(json.loads(evidence)["samples"]) == audit["live"]["samples"], "Evidence sample count")
    require(
        all(audit["live"][k] == v for k, v in audit["replayed"].items())
        and audit["replayed"]
        == {**audit["offline_judgment"], "prediction_sha256": bottle["prediction_sha256"]},
        "Default fast audit",
    )
    for repeat in timings["live"]:
        require(
            repeat["actions_sha256"] == bottle["actions_sha256"]
            and all(
                repeat["receipt"][k] == bottle[k]
                for k in ("prediction_sha256", "task_success", "instruction_success")
            ),
            "Latency reference mismatch",
        )
    old, new = median(timings["replay_worker_s"]), median(r["worker_s"] for r in timings["live"])
    rate = 80 * 3600 / elapsed
    print(f"80 singleton runs / 160 references; four width-two pairs matched. {rate:.1f} episodes/GPU-h.")
    print(f"Median scored worker: {old:.2f} -> {new:.2f} s ({100 * (1 - new / old):.1f}% less time).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Published groot-kit-native-review/episodes.jsonl")
    parser.add_argument("--records", type=Path, default=HERE / "records")
    parser.add_argument("--rerun", type=Path, help="Check fresh fixed_batch.py outputs at DOMAIN/ARM")
    options = parser.parse_args()
    verify(options.reference, options.records, options.rerun)
