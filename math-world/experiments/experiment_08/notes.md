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

## First trial, 2026-12-17: every instruction worked, the GPU was not busy enough

job-e4dffd, LSF 287639217, code f881e15, 1 H100, 20.2 minutes, 16,613 steps of the 30M model. Record and the tender's own files: branch exp-002a74, b1ede5e.

- **Busy 77.5%** over the job and 80.7% over the last 10 minutes; the line is 80%, the aim 95%. So it did not pass.
- Every instruction was followed while training ran, 10 to 120 steps after it was written: a mistaken one (refused, nothing changed), a pool with a mix (asked 2%, read 2.0%), an edit (one tensor, 2.00%), a rollback (10 steps later the weights were 9.6 from the snapshot gone back to and 175 from the one left).
- 907,000 pieces a second, so 8.8 hours for a full run with 15 snapshots. 43.6 s before the first step; a snapshot pauses training about 8 s; peak 17.3 of 81.6 GB.
- Scripts on 3 of Minerva's cores: opening a snapshot 0.45 s; everything inside for 32 questions 0.08 s; 432 new cases 2.5 s; each of the 80 heads cut in turn on 64 questions 11.5 s; a pool of 100,000 questions 94.6 s, of which 73 was a table now kept in `longest.json`. Training was no slower (908,000 against 906,000). The limits on cores and memory held; the 20-minute one was not tried there.
- One trial of 20 minutes says nothing about whether tending helps: kinds nobody touched rose as much.

**Changed after it.** Two things in each step made training wait until the GPU had finished everything: copying a batch from ordinary memory, and reading the slope's length. The GPU then had nothing to do while the next step was prepared. That this is the cause is a guess until it is measured. Now batches are copied from pinned memory, the slope is checked on the GPU, and up to 3 steps are lined up. On the laptop the new code gives exactly the old code's weights after 211 steps. `waited_s` in the log says how long training waited for data and for the GPU. Also from the tender's list: `fresh.check` asks every label the same sums, and `tender.md` gives the noise and what a rollback keeps.

**Anurag, 2026-12-17, through learn-ai-63:** "yes lets run it and then submit the full run". A 12-minute check of the new code goes first. If it is at least 80% busy over its last 10 minutes, with the whole job close to that, the full tended run follows at once; if not, nothing is submitted. The tender is to prefer data and practice, and to keep edits for what it has observed in the model.

## The speed check, 2026-12-17: failed, and what changed

job-a1a837, LSF 287640052, code e9f7789, 12.2 minutes, record at 7bea8f0 on exp-002a74. Busy 68.7% over the job, 77.0% over the last 10 minutes. So the two waits removed after the first trial were not the main cause.

- Steps 200 to 5,000: 801,000 pieces a second, about 33 ms a step spent waiting for a batch. After step 5,000: 930,000 and hardly any wait, yet the GPU never had a step lined up.
- The job used 3.8 cores on average, against 1.1 in the first trial. Same CPU model and slots, another host.
- A batch takes 3 ms to make by itself on the laptop. Experiment 4 measured on Minerva that making problems in a thread of the trainer slows the launching of GPU work by about 35%, against 1 to 5% from a separate process.

Anurag, through learn-ai-63: "lets do a", one more 12-minute check with the fix, then the full run on the same condition.

**Changed:** `feed.py` makes the batches in a process of its own. Torch uses 1 CPU thread. The log times each part of a step (`ms_a_step`) and, on the GPU, the time inside steps and between them (`gpu_ms_a_step`). `gpu-samples.csv` holds the busy share twice a second. `--bench`, for checks only, ends with the same step repeated on one batch that stays on the GPU, and a profile of 5 steps. Batches are always 128 x 512, so new shapes are not a cause here. On the laptop: the same weights as before after 211 steps, and the loop, restart and bad-slope tests pass again. If either process is killed, the other ends.

## The second check passed, and the full run is submitted (2026-12-17)

job-02dee9, LSF 287640604, code d5174b2, record at dfc0ba7 on exp-002a74. **Busy 97.7% over the last 10 minutes and 92.3% over the job,** both up to the one-batch comparison at the end. 1.07 million pieces a second, 19% above the first trial.

- On the GPU a step takes 56.4 ms, with 0.18 ms between steps. One batch kept on the GPU gave 56.2 ms, so feeding costs almost nothing now. Making batches in the training program was the cause.
- Loss at step 3,500 was 0.8617, against 0.8583 and 0.8594 before. That is noise: the three jobs read the same pieces at every logged step, the separate process gives the same batches as a direct draw (80 of 80), and the mean loss over steps 2,000 to 3,800 is 0.8789, 0.8793 and 0.8786.
- mem=64000 in project.env is for the whole job, 64 GB, as experiment 3's notes say; we peak at about 17. An earlier reading, that LSF multiplies it by the slots, was withdrawn by cc-minerva: an 8-slot job that asked for 32000 was granted 32,000 MB in all.
- Experiment 4 found that new batch shapes left its GPU idle, with cuDNN attention; switching that off gave 94 to 95% busy. Not our case in training, but worth using when scoring, where lengths vary.

**The full tended run:** req-b753b9, run folder `/sc/arion/scratch/patila06/learn-ai/runs/tended-30m-1`, EVERY=30000 MINUTES=645, -W 660. About 7.4 hours expected, snapshots about 28 minutes apart.

## The first control, approved (Anurag, 2026-12-17, through learn-ai-63: "yes")

After the tended run ends, the tender's own held-back questions and its probes are asked of experiment 3's plain 30M (mdl-a1161c, `final.pt` and the weights it saved during training), at the steps nearest the tended run's snapshots. No training. Planned on the laptop, from copies in `data/runs/maths-30m-snapshots/` with their sha256 checked against Minerva's, because scratch is purged after about 14 days.

- The plain run saved weights at steps that grow further apart: within 5,000 steps of the tended snapshots up to 120,000, and up to about 20,000 away after 300,000. So besides the nearest step, read the plain run's score between the two steps on either side.
- Functions were practised from instruction 5 on, after snapshot 5. Leave them out of the held-back count at every snapshot, so that all counts have the same denominator.

## Practice went past the agreed size limit, 2026-12-17 (found by learn-ai-63's question)

The agreed limit is experiment 4's generator sizes, short of DeepMind's extrapolation set. Measured on 8,000 questions a kind, the digits of both numbers together:

| | middle | most |
|---|---|---|
| training, arithmetic__add_or_sub | 10 | 17 |
| extrapolation, arithmetic__add_or_sub_big | 18 | 21 |
| the tender's long_add, 2 to 10 digits each (from step 153,280) | not measured | 20 |
| the tender's longer_add, up to 14 digits each (from step 185,730) | not measured | 28, and more with three numbers |

- **arithmetic__add_or_sub_big is not a clean extrapolation test for this run.** Read it apart from the other extrapolation kinds, and leave it out of any claim about reaching past practice. 13% of its questions are two whole numbers, the form practised; the rest have decimals.
- The other 14 extrapolation kinds look clean from the pools' code: products stay at 7 digits together (training 11, mul_big up to 13), chains at 9 numbers (the longer kinds have 10 or more), sorts at 8. To be checked again on the pools themselves after the run.
- Cause: `pools.py` limited only the longest single number (16 digits in training), and `tender.md` gave no sizes. Both are fixed on main. No tracked file may change on Minerva while the run is on, so the tender was sent the limit by message and asked to take both pools out by its next instruction.

**Forgetting, snapshots 1 to 6:** none seen. All 56 kinds are scored at every snapshot on 250 held-out questions. At step 180,000, 34 are at their best so far, and the largest fall from a best is 4.4 points (numbers__is_factor), about what chance gives.

**Back inside the limit.** Both long-sum pools were out of the mix from step 191,270, and from step 193,480 every pool in use is inside the limits (the tender's instructions 7 and 8; its table is `scripts/limits.out` in the run folder).

- By its estimate the model practised about 140,000 sums over the limit, of about 211 million questions read by then: 0.07%. 16% of long_add and 54% of longer_add were over. `arithmetic__add_or_sub_big` stays set apart all the same.
- Putting a sum in place of a number also makes a question longer, so parts of other pools passed the longest training question of their kind: deep_sort 39%, deep_div 18%, deep_add_or_sub 9%, and less in others. They are trimmed now. None had more than 9 numbers in a sum, 8 in a sort or 4 letters picked, which is what sets DeepMind's "longer" and "more" kinds apart.
- The 17 is right when zeros in front (0.000309) are not counted: none of 150,000 training questions is over it, and 50% of add_or_sub_big is. Counting every digit, 0.2% of training is over, which is why the tender found some respaced training questions past it.

## The full tended run (2026-12-17), done

job-1815f1, LSF 287641083, one H100, 445.9 minutes, GPU 99.2% busy, exit 0, no restart. 28,570,056,611 pieces, step 467,318. Record at a2c0f4b on exp-002a74, in `approaches/apr-18c353/mdl-a0d7cc/jobs/2026-12-17_0307-mdl_a0d7cc/`. **Read `tending/run-entry.md` there first:** the tender's own account, e318677. 18 instructions, 17 of them practice and one a note; no weight edits, no rollbacks. 17.3% of the questions read were the tender's. final.pt sha256 abb9326509024bf499febbca6a4a1cadf179acf70030c9166ed3d9c9a61cf9b5, on scratch only so far.

## The first control: the same questions asked of the untended 30M

`tend/control.py` and `tend/side_by_side.py`, on the laptop. The untended score is read between its two saved steps on either side.

- **The 56 kinds (14,000 held-out questions):** level all the way, within about a point. At the end 82.9% tended, 83.1% untended.
- **A sum in place of a number,** tended against untended. Five kinds held back, of 293: 195 / 170 at step 60,000, 198 / 179 at 90,000, 232 / 198 at 120,000, 245 / 207 at 150,000, 256 / 215 at 180,000, 243 / 223 at 210,000. Then rounding and solving went into practice (instruction 9, step 216,610), which leaves three kinds, of 180: 155 / 152 at 240,000, 161 / 157 at 270,000, 150 / 152 at 300,000, 155 / 155 at 330,000. From step 334,740 nothing in this set was held back.
- So tending brought the skill earlier, and plain training caught up. One run each, and the untended score itself moves by up to 18 of 293 between saved steps.
- **Functions of a sum,** f(2 + 10): 54 of 60 tended at step 420,000, after practice; 0 of 60 in the finished untended model.
- **Numbers in words with plus** followed from minus, times and "and" without practice (0 to 56 of 56 at step 210,000), then fell to 32 when that pool shrank.

Three statements made to learn-ai-63 during the run were wrong and were corrected: that the 293 held functions (it never did), that rounding and solving were still held back after snapshot 11, and that the rise at snapshot 8 was carrying over (part of it was practice).

**Sealed test, 2026-12-18 (scored on the laptop; the forms and the per-form table stay on the laptop).** Copied final.pt and the snapshots at steps 330,000 and 210,000; all three hashes match Minerva. Of 3,400 sealed questions: plain 30M final 661 (same as before), plain at step 313,968 702; tended at step 210,000 1,119, at step 330,000 1,201, final 1,158. The familiar twins of the same questions are level (plain 3,146, tended 3,155), so the gap is in reach to new forms, not in the base skills. Two of the 17 forms were practised by the tender in the end; without them: plain final 535, tended final 773, tended at 330,000 834 against plain at 313,968 594. The gain sits in a few forms close to what was practised; several forms gave 0 for every model, and some forms swing up and down between snapshots of the tended run.

**Still to do:** DeepMind's sets, dat-6d147b and the outside sets; a check of the pools against the size limits.
