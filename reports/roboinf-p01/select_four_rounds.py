"""Run one Kit evaluation with the union of the first four published rounds."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from roboscope_kit.runtime.benchmark.cli import main
from roboscope_kit.runtime.benchmarks.roboinf import factory


def select(rows, rounds):
    members = {cid: task for r in rounds[:4] for task, cid in r.items()}
    selected = [r for r in rows if r["case_id"] in members]
    assert len(rows) == 861 and len(selected) == len(members) == 32
    assert all(members[r["case_id"]] == r["task"] for r in selected)
    return selected


if __name__ == "__main__":
    rounds = json.loads(Path(sys.argv[1]).read_bytes())["rounds"]
    load = factory.cases
    with patch.object(factory, "cases", lambda m: select(load(m), rounds)):
        raise SystemExit(main(sys.argv[2:]))
