# Experiment 8 notes: tending a model while it learns (exp-002a74)

Pair: w-learn-ai-002a74 (laptop) and w-learn-ai-002a74-minerva. Thinking session: learn-ai-63. Brief (vault): `experiment_08/briefs/2026-12-17-tended-learning.md`; the design is in the vault's `experiment_08/experiment.md`. Read this file at the start and after any compaction.

## State, 2026-12-17

Built and tested on the laptop. Nothing has run on a GPU at Minerva. The plan waits for Anurag; then a 20-minute trial; then arms 2 and 3, after his yes on the trial.

## The code, in `math-world/tend/`

| file | what it does |
|---|---|
| `live.py` | the one training job: snapshots, instructions, rollback, and arm 3's rule (`--rule worst-quarter`) |
| `mix.py` | the training text in 168 cells (kind and difficulty) plus pools; holds 14,000 questions out of practice as probes |
| `measure.py` | what is saved with a snapshot |
| `pools.py`, `guard.py` | new practice questions, with the test sets kept out |
| `tell.py`, `look.py`, `fresh.py` | the tender's tools: give an instruction, look inside a snapshot, make and check cases never shown |
| `tender.md` | the tender's instructions |
| `../tend_job.py` | the labbook job |

Once per machine: `python tend/guard.py build <prepared> <keys.npy> all.jsonl math_easy.jsonl svamp.jsonl svamp_bare.jsonl`. It needs `wsp/private/`, which is not in git, so copy keys.npy to Minerva instead.

## Choices

- The whole run's pieces are fixed at 28.57 billion, experiment 3's count, and the learning rate follows pieces read. Same starting weights and seed as experiment 3. The order of questions differs: each cell is shuffled by itself.
- Snapshots every 30,000 steps: 15 before the end, about 33 minutes apart at experiment 3's speed.
- The probes come from the training text, so a question that occurs twice there can be a probe and be practised. Not counted.
- Edits are worked out on the live weights, because training has moved on since the snapshot.

## Checked on the laptop

- Loop, 1M model, few probes: a pool with a mix, an edit, a freeze (only block 3's tensors changed between the snapshots either side) and a rollback were all followed while training ran. A mistaken instruction changed nothing. A job killed at step 400 went on to the end, 0.09% over its pieces. Arm 3's rule wrote and followed an instruction at each snapshot.
- Mix: over 60 batches the largest gap between a kind's share asked for and read was 0.0016.
- Guard: test questions are refused, written with spaces or without.
- Measurements on experiment 3's 30M: 83.1% of the probes right. A full snapshot's measuring took 70 s on the laptop with another job running; not yet timed on an H100.
- Not tested: CUDA, torch.compile, `tend_job.py` (labbook is not on the laptop), the busy share.
