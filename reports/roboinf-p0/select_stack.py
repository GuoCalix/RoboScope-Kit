"""Limit a Kit evaluation to the four published stack_blocks cases."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

from roboscope_kit.runtime.benchmark.cli import main
from roboscope_kit.runtime.benchmarks.roboinf import factory


rounds = json.loads(Path(sys.argv[1]).read_bytes())["rounds"]
members = {r["stack_blocks"] for r in rounds[:4]}
load = factory.cases


def select(manifest):
    rows = load(manifest)
    selected = [r for r in rows if r["case_id"] in members]
    assert len(rows) == 861 and len(selected) == len(members) == 4
    assert all(row["task"] == "stack_blocks" for row in selected)
    return selected


with patch.object(factory, "cases", select):
    raise SystemExit(main(sys.argv[2:]))
