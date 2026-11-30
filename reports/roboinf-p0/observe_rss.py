"""Read simulator VmRSS when a Kit completion file appears (Linux inotify)."""
import ctypes
import json
import os
import select
import struct
import sys
import time
from pathlib import Path


def command(pid):
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")[:-1]


def find_processes(output, worker_id):
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = command(proc.name)
            if b"roboscope_kit.runtime.benchmarks.roboinf.worker" not in args:
                continue
            if args[args.index(b"--output") + 1] != os.fsencode(output):
                continue
            if int(args[args.index(b"--worker-id") + 1]) != worker_id:
                continue
            children = (proc / "task" / proc.name / "children").read_text().split()
            sims = [int(p) for p in children if b"--serve-fd" in command(p)]
            if len(sims) == 1:
                return int(proc.name), sims[0]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    raise RuntimeError(f"No live simulator for worker {worker_id} at {output}")


def run(output, stream, count):
    queue = output / "queue/completed"
    deadline = time.monotonic() + 480
    while not queue.is_dir():
        if time.monotonic() >= deadline:
            raise TimeoutError(queue)
        time.sleep(0.25)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    assert fd >= 0
    try:
        if libc.inotify_add_watch(fd, os.fsencode(queue), 0x80) < 0:  # IN_MOVED_TO
            raise OSError(ctypes.get_errno(), "inotify_add_watch")
        assert not list(queue.glob("item-*.json")), "Observer started late"
        processes, seen = {}, set()
        print("armed", flush=True)
        while len(seen) < count:
            if not select.select([fd], [], [], 1200)[0]:
                raise TimeoutError("No case completion")
            data = os.read(fd, 65536)
            offset = 0
            while offset < len(data):
                _, mask, _, size = struct.unpack_from("iIII", data, offset)
                offset += 16
                name = os.fsdecode(data[offset:offset + size].split(b"\0", 1)[0])
                offset += size
                if mask != 0x80 or not name.endswith(".json"):
                    raise ValueError((mask, name))
                path = queue / name
                row = json.loads(path.read_bytes())
                worker, cid = row["worker_id"], row["item_id"]
                if worker not in processes:
                    processes[worker] = find_processes(output, worker)
                parent, pid = processes[worker]
                status = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
                rss, unit = status["VmRSS"].split()
                now = time.time_ns()
                assert unit == "kB" and int(status["PPid"]) == parent and cid not in seen
                seen.add(cid)
                print(json.dumps(dict(worker_id=worker, worker_pid=parent, simulator_pid=pid,
                                      case_id=cid, task=row["group_id"], rss_kib=int(rss),
                                      sample_unix_ns=now, completion_mtime_ns=path.stat().st_mtime_ns)),
                      file=stream, flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    with Path(sys.argv[2]).open("x") as stream:
        run(output, stream, int(sys.argv[3]))
