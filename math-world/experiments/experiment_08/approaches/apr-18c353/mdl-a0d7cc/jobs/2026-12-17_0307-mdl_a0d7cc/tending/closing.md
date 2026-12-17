# How the tended run closed

- Training ended by itself on 2026-12-17 at 10:33 EST, step 467,318, 28,570,056,611 pieces, exit 0. One job, no restart.
- Probes right, by snapshot (step in thousands): 30: 58.1%, 60: 64.1, 90: 66.7, 120: 69.2, 150: 70.3, 180: 71.7, 210: 72.8, 240: 74.4, 270: 75.3, 300: 76.6, 330: 78.3, 360: 79.7, 390: 80.8, 420: 82.0, 450: 82.9, closing 82.9 (82.85).
- The closing snapshot was measured on the probes only. The tender's own judging questions ran on the job's spare cores, which ended with the job, so they stop at step 450,000.
- 18 instructions: all were practice (pools and the mix), except 15, a note. No edits to the weights and no rollbacks.
- `job.err` ends with a connection error from the process that prepares batches. It was cut off when training had finished and the weights were written; nothing was lost.
- Weights, on scratch: `/sc/arion/scratch/patila06/learn-ai/runs/tended-30m-1/final.pt`, 126,659,896 bytes, sha256 `abb9326509024bf499febbca6a4a1cadf179acf70030c9166ed3d9c9a61cf9b5`. All 16 snapshots are beside it with their weights; the loop itself keeps `resume.pt` for the last four only.
- Left out of git for size: the pools (3 GB in the run folder). `scripts/pools*.py` makes them again; `pools/*.json` holds each one's counts, examples and solver.
- No test set was looked at or scored.
