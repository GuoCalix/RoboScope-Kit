"""Verify paired shadow receipts offline against the published RoboInF reports."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def index(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError(f"Duplicate record: {k}")
        out[k] = row
    return out


def verify(reports, receipts, sample):
    """Each live record must correspond to one independently published decision."""
    clear = reports / "groot-clear-861/public-replay"
    ref = index(lines(clear / "receipts.jsonl"), lambda r: ("test", r["case_id"]))
    if len(ref) != 861:
        raise ValueError("Expected 861 independent clear receipts")
    annotated = {}
    for path in sorted((clear / "predictions").glob("*.jsonl.gz")):
        with gzip.open(path, "rb") as stream:
            for raw in stream:
                pred = json.loads(raw)
                k = (pred["domain"], pred["case_id"])
                if (
                    k in annotated
                    or hashlib.sha256(raw).hexdigest() != ref[k]["prediction_sha256"]
                    or len(pred["actions"]) != pred["action_count"]
                ):
                    raise ValueError(f"Invalid clear prediction: {k}")
                annotated[k] = dict(
                    ref[k], task=pred["task"], action_count=pred["action_count"]
                )
    if ref.keys() != annotated.keys():
        raise ValueError("Incomplete archive")
    rounds = json.loads(sample.read_bytes())["rounds"][:4]
    random = index(
        (
            r
            for r in lines(reports / "groot-kit-native-review/episodes.jsonl")
            if r["path"] == "kit"
            and r["domain"] == "test_random"
            and 1 <= r["round"] <= 4
        ),
        lambda r: (r["round"], r["task"], r["case_id"]),
    )
    if random.keys() != {
        (i, t, c) for i, tasks in enumerate(rounds, 1) for t, c in tasks.items()
    }:
        raise ValueError("Random workloads do not match the frozen sample")
    truth = {("archived", *k): r for k, r in annotated.items()}
    for (i, _, cid), r in random.items():
        truth["archived", "test_random", cid] = r
        if i == 1:
            truth["fresh", "test_random", cid] = r
    measured = index(
        lines(receipts), lambda r: (r["source"], r["domain"], r["case_id"])
    )
    if truth.keys() != measured.keys():
        raise ValueError(
            f"Coverage mismatch: missing {len(truth.keys() - measured.keys())}, "
            f"unexpected {len(measured.keys() - truth.keys())}"
        )
    counts = Counter()
    for k, row in measured.items():
        expected = truth[k]
        fields = [
            "case_id",
            "task",
            "domain",
            "prediction_sha256",
            "action_count",
            "task_success",
            "instruction_success",
        ]
        if k[0] == "fresh":
            fields.append("actions_sha256")
        if any(
            type(row[f]) is not type(expected[f]) or row[f] != expected[f]
            for f in fields
        ):
            raise ValueError(f"Independent result differs: {k}")
        if (
            row["samples"] != row["physics_steps"] + 1
            or row["passive_steps"] != 250
            or row["physics_steps"] <= 250
            or row["protocol"] != "roboinf.paper_table.origin_archive.v2"
        ):
            raise ValueError(f"Invalid evidence clock or protocol: {k}")
        counts[k[:2]] += 1
    return {"/".join(k): n for k, n in sorted(counts.items())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", required=True, type=Path)
    p.add_argument("receipts", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            verify(
                args.reports,
                args.receipts,
                Path(__file__).with_name("review-sample-v1.json"),
            )
        )
    )
