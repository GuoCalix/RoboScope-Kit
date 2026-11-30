"""Plot the board samples in elapsed time and simulator RSS in completion order."""
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), constrained_layout=True, sharey="row")
    for col, domain in enumerate(("test", "test_random")):
        run = ROOT / "runs" / domain
        with (run / "board.csv").open() as stream:
            samples = [(datetime.fromisoformat(t.replace("/", "-")), int(v)) for t, v in csv.reader(stream)]
        t0 = samples[0][0]
        ax, rss_ax = axes[:, col]
        ax.plot([(t - t0).total_seconds() / 60 for t, _ in samples], [v for _, v in samples], lw=0.8)
        ax.set(title=domain, xlabel="Minutes since board monitor started", ylabel="Whole-board GPU memory (MiB)")
        by_pid = defaultdict(list)
        for row in map(json.loads, (run / "rss.jsonl").read_text().splitlines()):
            by_pid[row["simulator_pid"]].append(row)
        start = max(records[0]["sample_unix_ns"] for records in by_pid.values()) / 1e9
        end = min(records[-1]["sample_unix_ns"] for records in by_pid.values()) / 1e9
        mid = (start + end) / 2
        for left, right in ((start, mid), (mid, end)):
            used = [v for t, v in samples if left <= t.replace(tzinfo=timezone.utc).timestamp() < right]
            print(f"{domain}: {len(used)} samples in half-window, median {median(used):g} MiB")
        for pid, records in sorted(by_pid.items()):
            rss_ax.plot(range(1, len(records) + 1), [r["rss_kib"] / 1024 for r in records],
                        "o-", markersize=4, label=str(pid))
        rss_ax.set(xlabel="Completed cases in this simulator", ylabel="Simulator VmRSS (MiB)",
                   xticks=range(1, 10), xlim=(0.75, 9.25))
        rss_ax.legend(title="Simulator PID", fontsize=8, ncol=2)
        for axis in (ax, rss_ax):
            axis.grid(axis="y", alpha=0.25)
    fig.savefig(ROOT / "memory.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
