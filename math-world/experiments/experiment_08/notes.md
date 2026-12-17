# Experiment 8 notes: tending a model while it learns (exp-002a74)

Pair: w-learn-ai-002a74 (laptop) and w-learn-ai-002a74-minerva. Thinking session: learn-ai-63. Brief (vault): `experiment_08/briefs/2026-12-17-tended-learning.md`; the design is in the vault's `experiment_08/experiment.md`. Read this file at the start and after any compaction.

## State, 2026-12-17

Built and tested on the laptop. Anurag approved the trial: "agreed that all 3 is the best form. and maybe we start there to see if this method even works. and then we can do control experiments and stuff later to make it more concrete". One full tended run follows once he has seen the trial. The automatic tender (arm 3) and other controls come later; its rule is already in `live.py`.

His other decisions, through learn-ai-63:
- The tender may reweight and reorder the data, make more of the same, and make new kinds of question. Answers always come from a rule (the generator or a solver), never from Claude.
- Practice stops at experiment 4's generator limits, short of DeepMind's extrapolation set.
- The tender's own compute is `side.py`: scripts on 3 of the training job's 8 cores ("i like this solution. its pretty good"). A service on the training GPU is added only if Minerva's timings show the CPU is too slow, and goes to him first. The login node is for reading and writing files only. Anything like training a sparse autoencoder gets its own short job.
- The spacing failure doesn't count as noticed by the tender, because its instructions name it.

**The sealed set:** 3,400 questions, sha256 9a45575ce1a720f00198f8ba8679e3f4b53273e042c34dc76253b7e54b7bc44f, frozen 2026-12-17. It is the main measure of general rules. It is kept on the laptop only, and nothing about its contents goes in this repo or to Minerva before the tended run ends. None of its questions is in the training text (all 111,999,888 looked up; 100 of 100 planted ones were found). Every answer was worked out twice, by two methods. Its questions are in the guard's keys, so practice refuses them.

## The code, in `math-world/tend/`

| file | what it does |
|---|---|
| `live.py` | the one training job: snapshots, instructions, rollback, and arm 3's rule (`--rule worst-quarter`) |
| `mix.py` | the training text in 168 cells (kind and difficulty) plus pools; holds 14,000 questions out of practice as probes |
| `measure.py` | what is saved with a snapshot |
| `pools.py`, `guard.py` | new practice questions, with the test sets kept out |
| `tell.py`, `look.py`, `fresh.py` | the tender's tools: give an instruction, look inside a snapshot, make and check cases never shown |
| `side.py` | runs the tender's scripts on the job's spare cores, so nothing heavy runs on the login node |
| `tender.md` | the tender's instructions |
| `../tend_job.py` | the labbook job |

Once per machine: `python tend/guard.py build <prepared> <keys.npy> all.jsonl math_easy.jsonl svamp.jsonl svamp_bare.jsonl`. It needs `wsp/private/`, which is not in git, so copy keys.npy to Minerva instead (sha256 a8cc6fb0d94cad72ae393bd0499f266d34b40f9a01b86639a5c58f493878bbc0).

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
- Two kills in a row: an instruction first followed at step 210 was followed at step 210 again.
- Scripts: one that crashes, hangs or leaves a child running is stopped alone. The limits on cores and memory work on Linux only, so they are not tested yet.
- Not tested: CUDA, torch.compile, `tend_job.py` (labbook is not on the laptop), the busy share.
