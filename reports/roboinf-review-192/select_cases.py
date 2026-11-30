"""Filter the published round-1 membership in actual release-table order."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from roboscope_kit.runtime.benchmark.cli import main
from roboscope_kit.runtime.benchmarks.roboinf import factory

sample = json.loads(Path(sys.argv[1]).read_bytes())["rounds"][0]
load = factory.cases


def select(manifest):
    rows = load(manifest)
    chosen = [r for r in rows if r["case_id"] in sample.values()]
    assert len(rows) == 861 and len(chosen) == len(sample) == 8
    assert all(sample[r["task"]] == r["case_id"] for r in chosen)
    return chosen


if __name__ == "__main__":
    with patch.object(factory, "cases", select):
        raise SystemExit(main(sys.argv[2:]))
