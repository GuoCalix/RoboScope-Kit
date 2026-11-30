# RoboInF P0/P1 validation

Evidence for [#226](https://github.com/MINT-SJTU/RoboScope-Kit/issues/226)
and [#233](https://github.com/MINT-SJTU/RoboScope-Kit/pull/233).
The results come from Kit `main` at `9c172a8` and the PR head `843909d`,
using the published GR00T N1.7 C2C 30K checkpoint. See [reproduction](REPRODUCE.md)
for the full revisions and command templates.

## P1: Kit-managed GR00T

Each arm ran the same 64 cases: 32 in `test` and 32 in `test_random` from
rounds 1–4. The four runs were serial on one A100-SXM4-80GB (driver
570.133.20), K4/g1, strict, singleton inference, no cache and no MPS.
All 128 predictions match both published references on prediction SHA-256,
action SHA-256/count, and per-case TR/JR. No worker failures, OOMs or
recycles were recorded. The managed arm did not set
`ROBOSCOPE_ROBOINF_METHOD` or start an external model server.

| Domain | TR / JR (each arm) | External, s | Managed, s | Time change |
| --- | ---: | ---: | ---: | ---: |
| `test` | 8 / 3 | 835.60 | 823.29 | -1.47% |
| `test_random` | 7 / 6 | 844.17 | 863.00 | +2.23% |
| Both, sum | 15 / 9 | 1,679.76 | 1,686.29 | +0.39% |

Times are `phase_timings.evaluation_s` and exclude policy load and external
server startup. There is one run per arm/domain. The random slowdown is
not confined to the last completion: median completion shifted from 590.6
to 605.5 s and reported steady steps/s from 23.10 to 22.33, with no change
in actions or outcomes. Workers finished different case assignments;
the traces cannot isolate a cause or distinguish a repeatable slowdown
from run-to-run variation. This does not establish a per-domain non-regression
or a multi-GPU speedup.

Kit attributed 6,832,521,216 bytes (6.36 GiB) to the managed replica in each
domain. It reported zero for the external client replica because the model
was in a separate process. Whole-board peaks from 200 ms samples were
21,640 / 21,928 MiB (external / managed) in `test`, and 21,672 / 21,704 MiB
in `test_random`. These are board measurements, not per-replica estimates.
Kit policy-load times were 7.99 / 29.35 s and 8.02 / 30.19 s, respectively;
the external numbers do not include loading the model in the ZMQ server.

## P0: simulator reuse and install check

One simulator per domain ran the four `stack_blocks` cases in published
round order 1, 4, 2, 3 (PIDs 151547 and 160188). All eight matched both
published references, including all actions and both judgments. Each
executed 1,000 actions; TR and JR were both false for all eight, as in the
references. The last three cases in each domain ran on a reused simulator.

The [clean-build receipts](build/) are a separate gate. **P0.2 was pending
at export**, not a pass. The first mirror returned HTTP 403, and the next
two download-limited attempts were superseded. The running attempt used
unchanged main and package versions, starting from an empty directory and
using official PyPI with hash-verified cached wheels. The rollout
evidence uses a provisioned runtime and does not attest a clean install.

## Independently verify

```bash
python3 verify_evidence.py --allow-pending-build --summary
python3 verify_evidence.py --allow-pending-build | cmp - comparison.json
```

`comparison.json` has per-case hashes and scores, actual P0 PID order, and
P1 timing and memory summaries. The run subdirectories include the
compressed prediction bytes, completion records and redacted Kit results.
`episodes-reference.jsonl` is from RoboInF `d992202`; its SHA-256 is
`a9296612b2b6001798962bb15062f5f28ae2e9e8f403e72492806500ba9dc16d`.
