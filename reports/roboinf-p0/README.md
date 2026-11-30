# RoboInF P0 verification

Evidence for [RoboScope Kit issue #226](https://github.com/MINT-SJTU/RoboScope-Kit/issues/226).
The rollout uses Kit `main` at `9c172a8`, the published GR00T N1.7 C2C 30K
checkpoint and the first four published `stack_blocks` cases in each domain.
The existing pinned simulator runtime was used for this rollout, independently
of the empty-directory installation check.

| Domain | Completed | Simulator PID | Completion order (published round) | TR / JR |
| --- | ---: | ---: | --- | --- |
| `test` | 4 | 151547 | 1, 4, 2, 3 | 0 / 0 |
| `test_random` | 4 | 160188 | 1, 4, 2, 3 | 0 / 0 |

Each case executed 1,000 actions. All eight prediction SHA-256 values, action
hashes and counts, and per-case TR and JR match both the published Kit and
native records. The last three cases in each domain used an already-used
simulator. There were no worker failures, OOMs or recycles. All cases score
false in both reference paths as well; this is a residency check, not a
positive scoring example or a full-domain result.

The clean-build gate was **pending** at the time of this snapshot. The first
package mirror returned HTTP 403 for `warp-lang==1.2.1`. Two bandwidth-limited
attempts were superseded. The current fresh build uses the original script
and pins with official PyPI and hash-verified cached wheels. A successful
`roboscope check roboinf` is still required. See the [build receipts](build/).

`comparison.json` contains the per-case checks and completion order.
`stack_blocks/` contains raw compressed predictions, redacted Kit results and
PID observations. From any directory, audit the snapshot with
`python3 /path/to/report/verify_evidence.py --p0-only --summary`.
See [the reproduction instructions](REPRODUCE.md) for pins and commands.
P1 is tracked separately in [draft PR #233](https://github.com/MINT-SJTU/RoboScope-Kit/pull/233).
