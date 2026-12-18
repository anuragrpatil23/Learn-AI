# Experiment 3 notes: a transformer that learns maths from text, at five sizes

Pair: w-learn-ai-936cac (laptop) and w-learn-ai-936cac-minerva. Thinking session: learn-ai-63.
Briefs (vault): `execution/experiments/experiment_03/briefs/2026-12-08-pair-maths-from-text.md` and `2026-12-08-snapshots-first.md`.
Read this file at the start and after any compaction.

## Decided

- **2026-12-08, the menu, frozen** (`menu.py`, `menu.json`, commit 64b6b14). Counted over all 111,999,888 training questions. 354 pieces: 3 marks (`<pad>`, `<end>`, `<sep>`), 51 single letters, 10 digits, 18 symbols with the space, 282 words. Letter strings that are not words sit in three places only, and there they are always cut into letters: the probability letter bag after "from ", the letters after "sequence ", and numbers in bases above 10 (letters a to f in the two base kinds). All 282 words are real template words, the generator's misspellings included ("twelths", "fourteeen", "fourty").
  - 53.8 pieces per question (48.4 question, 5.4 answer), 55.8 with the two marks. Longest question 187 pieces.
  - The test sets cut with no unknown piece. Five words occur in tests but never in training and are cut into letters: "Five" (9,897, the extrapolation probability kinds' "Five letters picked"), "half" (115), "twentieths" (59), "twelth" (16), "fourteenth" (3).
- **Budget:** 512,000,000 questions read (the paper's 500,000 x 1,024) = 27.5 billion pieces of text, 28.6 billion with marks. 4.57 passes over the training set, each pass a fresh shuffle of easy, medium and hard together.
- **Data arrays** (`prepare.py`, on the laptop at `data/prepared/`, out of git): per split, tokens.bin (uint16), offsets, sep position, kind, difficulty. Train 6,249,183,398 pieces (12.5 GB).

## Run

- 2026-12-08, laptop, 1m, 310 steps (scratch, not a run): 249k pieces/s on MPS; loss 5.78 to 2.37 in 300 steps; resume from checkpoint works; windows 93% full.

## Learnt

- The laptop would need about 32 hours for the 1M model's full budget, past the brief's 12-hour line, so the 1M run goes to a Minerva GPU.
- Minerva queue: 6-hour cap per job, so long runs are chains of jobs that resume from `ckpt.pt`. One node per job (no multi-node launch in labbook). b200 hosts: 8 x B200 (~180 GB each); h100nvl: 4 x H100 80 GB.

## 2026-12-08, the snapshots for the picture (sg-49b14d), built and tested on the laptop

- `snapshots.py` (recorder inside `train.py --snapshots 1`) and `world.py` (counted shares, from the training set). Commits 6c040d1 and the next.
- Test: 1m, 1,100,000 questions, 6 snapshots (scratch, not a run). Every check passed at every snapshot: shares add to 1 (float64), score slopes equal share - 1 and share, each piece's slopes add to the averaged slope, and the slow nudge on the 3 chosen weights matches the slope to 4 digits. Forward-mode slopes need attention written out (`model.PLAIN_ATTENTION`, snapshots only), as PyTorch's fused attention has no forward-mode slope.
- A snapshot is about 1.0 MB (cap 2 MB). About 40 s each on the laptop (float64 on the CPU plus the 2,800-question curve evaluation).
- world.json: 1.97 MB; 155 one-piece conditions; the 2-piece counts folded over their first piece give back the 1-piece counts exactly; none of the 20 held-back extrapolation questions occurs in training. 6.5 minutes over the 6.25 billion training pieces.
- The drawn batch, chosen positions, chosen weights, held-back questions and curve evaluation set depend only on the seed (7) and the data, so world.json counted from the test run's run.yaml serves the real run too (to be checked: same run.yaml drawn batch).
- Share of spread held by the 3 arrow directions in the test model: 0.29 (an untrained model; the real one will be read at the end).

## 2026-12-08, speed trials (random pieces, 1 H100 each unless said; jobs in approaches/apr-e56439/<mdl>/jobs/)

- 1m 3.38M pieces/s (2.4 h for 28.6B), 10m 1.63M (4.9 h), 30m 0.948M (8.4 h), 300m 172.6k with MICRO=64, peak 38.9 GB (46 h on 1 GPU). 3b on 4 H100 waiting for a node.
- check_flex: flex vs dense mask 3.5e-06, compiled 3.0e-06 (scores up to 2.6).
- B200 hosts are closed to acc_rg_HPIMS (LSF limit aims_limit); the two B200 trials were killed.
- Plan sent to learn-ai-63 for Anurag (2026-12-08): the 1M run with snapshots as its own item; the dataset copy to Minerva, B200 access, the 6-hour chain, storage and keeping final models, and training on question pieces as decisions for him.

## 3B trial waiting for a node (2026-12-08, evening)

The 3b trial on 4 H100 (job 285004112) has waited about 1.5 h. No h100nvl host in the gpu or gpuexpress queues had 4 GPUs free; most had at most 1. Every job in a 3B chain needs a whole 4-GPU node, so the waits between jobs could make the calendar time much longer than the compute time. This goes to Anurag with the plan. Asked the partner to also run the trial on 2 H100 (GPUS=2 MICRO=2). Each GPU holds a full copy of the model either way, so 2 GPUs answer whether 3B fits in 80 GB without splitting the weights. The 4-GPU job stays queued to get the real speed.

## Anurag's decisions on the plan (2026-12-08, via learn-ai-63)

- 1M run with snapshots: approved. Dataset copy to Minerva: approved, checked by sha256 against the laptop copies (data-sha256.txt).
- Train on question pieces as well as answers: approved. If 30M falls short of the paper, a 30M answers-only run is the check, brought to him first.
- H100 only; B200 is out of the plans.
- The 6-hour chain isn't needed: jobs run up to the gpu queue's real wall-time limit (asked cc-minerva via the partner), checkpointing every 30 minutes.
- Final weights of every size are copied to the laptop drive (1M to 300M also kept on work). Checkpoints are deleted only after that copy is checked. Tell cc-minerva before 3B's ~55 GB peak on scratch.
- "Five" spelled out in letters: fine.
- Batch size is free; only the ~27.5B pieces read is fixed. 1M, 10M and 30M keep ~1,090 questions per step (128 windows). For 300M and 3B, the batch is chosen by a short test of loss per piece read at two batch sizes near the critical batch size, with the learning rate retuned; the choice and the test go in these notes.
- Order and the 30M 60% stop rule stand.

The plan from here: a CUDA smoke test of the snapshot path (4 snapshots, 400 steps), then the full 1M run under mdl-ed89bc.

## The smoke test on Minerva, and the snapshot fix (2026-12-09)

- Data on Minerva: tarball, menu.json and all 18 prepared files match data-sha256.txt (partner's data job 285027464; prepare took 11 minutes on 4 cores).
- The first CUDA smoke test (job 285027593) was killed at the 30-minute trial limit around step 100. Every snapshot's checks passed, but each snapshot took about 5 minutes, which would have added 5-8 hours to the 1M run. Nearly all of that was the curve's accuracy, which ran greedy decoding on 3,200 questions: one small forward pass per answer piece, up to 100 per prompt-length group. The untrained model at step 0 never says `<end>`, so every group ran to the safety stop.
- Fix: the curve's accuracy now comes from one pass with the right pieces fed in. A question counts as right when the most likely piece is the right one at every answer position. That gives the same yes or no as greedy decoding, because greedy follows the right answer for as long as each pick is right, and the first wrong pick makes it wrong. Checked on the laptop on two models, 3,000 interpolation and 3,000 extrapolation questions each: the same answer on all 12,000, at 0.2-0.3 s against 16-57 s. Final scoring of each size still uses real greedy decoding (evaluate.py), as the brief says.
- analyse() now resets the written-out attention in a `finally`, so an error inside it can't leave training on the slow path.
- Laptop check after the fix: 40 steps with 3 snapshots in 25 s, checks passed.
- Smoke rerun on Minerva (job 285028192, 7afdc6c): snapshot checks passed, each snapshot about 1 s. Two findings. First, 3 files, not 4: snapshot steps are spread over the whole budget, so MAX_STEPS below the budget's steps cuts off the last one (a settings mismatch). Second, after the prefetched batches ran out, training on real data fell to 8k-750k pieces/s. Every question is a small read at a random place in the 12.5 GB tokens.bin on the shared GPFS disk. The random-pieces trials never read the disk, so they didn't show it.
- Fix: train.py reads the training pieces into memory once (`--ram 1`, the default; RAM=1 in job.py). On the laptop, packing a 128-window batch from memory takes 2.1 ms, a ceiling of about 30M pieces/s, ten times the 1M model's GPU speed. Losses unchanged (same loss at step 10). Each process holds 12.5 GB, so a 4-GPU job needs about 50 GB for the data alone; the job requests 64 GB.
- Trial with the loader fix (job 285030151, 204e850): 3.47M pieces/s steady on real data, the same as on random pieces. The 1M run needs about 2.3 h plus snapshots. Still 3 files, because the loop ended at the budget before the snapshot due at the last step. Fix: after the loop, the end-of-training snapshot is taken if it is due. No update follows it, so its table sizes have weights only. Laptop, budget 437,000 (400 steps): 4 snapshots (0, 1, 20, 400), all checks passed, arrows written into each.
- A loss spike at step 9 in that trial (8.65, back to 3.67 at step 10). The 400-step budget has a 4-step warmup to lr 3e-3. The laptop run with the same budget also spikes at step 9 (5.71), and the 1,010-step budget (10-step warmup) didn't, so the cause is the short warmup, not the loader. The full run warms up over about 4,700 steps.

## Minerva side (w-learn-ai-936cac-minerva), 2026-12-08 to 2026-12-09

- Environment: queue project `learn-ai` = `Learn-AI/math-world`, venv `/sc/arion/scratch/patila06/venvs/learn-ai-venv` (torch 2.14.1+cu130, numpy 2.5.5, pyyaml 6.0.4, labbook a2d4955; `requirements.txt`). `project.env`: gpuexpress, 1 GPU, `select[h100nvl||b200]`, `DATASET_ID=dat-50e8d8` (empty as-run dataset; labbook refuses a submission without one). `.model.env` (private, not in git): `MODEL_KIND=pipeline`, `MODEL=math-world`, `MODEL_ID=math-world`.
- `job.py` is the module labbook runs: settings arrive as environment variables and become train.py flags; it samples peak GPU memory (nvidia-smi), copies train_log/config/state/examples into the job folder and writes the results to run.json. `data_job.py` checks, unpacks and cuts the dataset through the queue.
- labbook fixes this needed (cc-minerva, pushed with Anurag's approval as labbook a2d4955): a pipeline job sent an empty MODEL_PATH, which bsub refused ("Invalid syntax for option -env"); a conditional sub-goal's pass written as text crashed `labbook run new`. Also: `labbook tag <run-id>` looks in `Learn-AI/experiments`, so in this repo give it the run's folder path.
- The queue's wall-time cap is now 21600 min, the same as LSF gpu (cc-minerva, on Anurag's word); the 6-hour cap noted under Learnt no longer holds. gpuexpress allows at most 900 min. Trials stay at -W 30 or less.
- LSF memory requests (`rusage[mem=]`) are per job, not per core (a 4-core job asking 32000 got a 31 GB limit).
- Cores are scarce on the GPU hosts at night: a 32-core and then a 16-core data job could not be placed; 4 cores placed at once. B200 hosts are closed to acc_rg_HPIMS (aims_limit, SLOTS 0 on lg01e/).
- Dataset dat-ba8885 on Minerva: `/sc/arion/scratch/patila06/datasets/dat-ba8885/` (tarball 2.2 GB, unpacked 7.8 GB, prepared 13 GB), record in `math-world/scratch/datasets/dat-ba8885/dataset.json`. Data job 285027464: unpack 0.9 min, prepare 11.0 min on 4 cores, all files match.
- Smoke trial that passed: job 285030237 (3f6a4fb), BUDGET=437000 MAX_STEPS=400 N_SNAPSHOTS=4: 4 snapshots (0, 1, 20, 400), all checks passed, 3.38M pieces/s after step 100, peak GPU 3.3 GB, 1.3 min. Out: `/sc/arion/scratch/patila06/learn-ai/runs/2026-12-09_0154-mdl_ed89bc`.
- The full 1M run is queued as req-3b94b9 (KIND=full, mdl-ed89bc, SIZE=1m, DATA=prepared, COMPILE=1, SNAPSHOTS=1, default budget, -q gpu -W 480, 1 H100, 4 cores, 64 GB). At 02:35 EST on 2026-12-09 it waited behind 962 older interpretability full-run requests (queue full, oldest first), maybe 5-10 h before it starts. Reordering is a queue decision for Anurag through cc-minerva.
- Still queued: the 3b trials on 4 H100 (req-0d592a, job 285004112) and 2 H100 (req-2b8814, job 285019734), both waiting for a node.

### 1M full run (2026-12-09), DONE

- job-0eb99e, LSF 285040720, request req-3b94b9, code 0f93197, 1 H100 on lg03e13. Ran 07:10 to 09:33 EST (142.6 min).
- 468,315 steps; 512,000,098 questions, 28.57B pieces (4 epochs). Exit 0.
- Speed after warmup: 3.38M pieces/s. Peak GPU memory: 3.3 GB.
- Last logged loss (step 468,300): 0.804 overall, 0.845 on question pieces and 0.497 on answer pieces. Answer loss by area: calculus 0.14, comparison 0.10, measurement 0.22, algebra 0.45, probability 0.51, arithmetic 0.53, polynomials 0.69, numbers 0.71. The learning rate was still 3e-4 at the end.
- Snapshots: 91, none failed; share_of_spread_held 0.218.
- Out: /sc/arion/scratch/patila06/learn-ai/runs/2026-12-09_0708-mdl_ed89bc (picture 90 MB, picture_raw 18 MB).
- Weights, kept on Minerva and listed in run.json big_files:
  - final.pt: 4,137,408 bytes, sha256 d3eedd8d6dcb0b128d78631aae5f0f9e30851ae671e382354b33c7b0d5e11844.
  - ckpt.pt: 12,425,895 bytes, sha256 0399229777014550df8227172fa691e440728a968fb8cd3ebe8518c9e7cda6cf.
  Per Anurag, the checkpoint is deleted only after the final weights have been copied to the laptop and checked there.

## The 1M run (2026-12-09)

- job-0eb99e (LSF 285040720, code 0f93197): 142.6 min on 1 H100, 512,000,098 questions, 28.57B pieces, 468,315 steps, 3.38M pieces/s. 91 snapshots, none failed; the top 3 directions of the final input table hold 0.218 of its spread. final.pt and ckpt.pt copied to the laptop (data/runs/maths-1m/), sha256 matching. The picture (run.yaml, model.yaml, curve.json, world.json, 91 snapshots, 90 MB) is in the vault at model-diagrams/training/maths-1m/. world.json was counted from this run's run.yaml: fold check passed (0 mismatches over 155 conditions), all 20 held-back questions occur 0 times in training.
- Scoring trial on Minerva (100 per kind): greedy and the one-pass reading disagreed on 1.4% of interpolation answers under bfloat16. On the laptop in float32, on the same questions, 0 of 7,100 disagree, so the cause is rounding, which flips near-ties differently in the two paths. Scoring now runs in float32 (evaluate.BF16 = False), and the greedy batch goes up from 512 to 4,096, because the trial's time was spent on many small decode calls. Disagreeing cases are now listed in scores.json (up to 200).

- Queue rule (Anurag, 2026-12-09): any job that fits inside the gpuexpress wall-time limit goes to gpuexpress, full runs as well as trials. Asked cc-minerva to let labbook route full runs there.
- gpuexpress allows up to 900 min (default 120; bqueues -l). labbook already passes a request's -q to bsub, so no change was needed. 10M (~5 h) and 30M (~8.5 h) fit; 300M on 4 GPUs (~12 h) likely fits too.
- 1M full scoring (f984d67, 2.4 min on gpuexpress): interpolation all_kinds 0.3546, extrapolation 0.2767 (greedy). 204 interpolation questions had greedy right and the one-pass check wrong, all in numbers__is_prime, is_factor and place_value. The cause was a bug in pack(), not rounding. When the 20x look-ahead ran out before the batch's windows were full (only with very short questions, as in kinds scored in order), the part-filled last window was dropped, but its questions were still counted as read. In scoring, their rows stayed empty (wrong, no loss). Fixed: that window is kept. On the laptop, the old code left 64 of 4,000 is_prime rows empty; the new one leaves 0, and greedy and one-pass agree on all four kinds tried. Training wasn't affected: with the kinds mixed, 2,560 questions always fill more than 128 windows. The snapshot curve may have under-counted a few short questions in the numbers area. The greedy accuracies stand; the scoring is rerun at the fixed commit so the losses include every question.
- 1M rescoring at 5b5e81d (be12771, job 2026-12-09_1548, which supersedes 1536): one_pass_disagree 0 on both sets; per-area numbers unchanged to 4 decimals. Interpolation all_kinds 35.5% (answer loss 0.630), extrapolation 27.7% (1.219). Numbers scores higher on extrapolation (79%) because its two extrapolation kinds are the easiest (place_value_big 66%, round_number_big 93%). Single-step kinds are nearly solved (place_value 99.9%, round_number 98.2%), their _composed versions far less so.
- 1M report sent to learn-ai-63 (2026-12-09), with the open question of how cells cite scoring jobs. 10M started next: trial, then the full run on gpuexpress.

## For the picture: full weights, the input table and the loss surface (2026-12-09)

- Anurag asked for three looks from a reference video (a glowing 3D point cloud, a weight matrix as a 3D bar field, tokens as coloured strips), and for a real loss surface. He agreed to rerun 1M for the surface.
- snapshots.py now writes the input table at every snapshot to picture/input_table/<step>.f16 (float16, rows in menu order, with index.json). Done for 1M from the raw files: 92 files, 8.2 MB, in the vault. With `--weight-snapshots` (default on under 50M parameters) it also saves every weight at every snapshot to picture_raw/<step>.weights.npz, on scratch, not in the vault. For 300M and 3B that would be tens to hundreds of GB, so it is off there until decided.
- landscape.py: the loss on the drawn batch over the flat slice spanned by the two directions the run moved in most (principal components of the snapshots' distances from the final weights, Li et al. 2018), on a 31 x 31 grid, with every snapshot placed on it. It records the share of the path the slice holds, and each snapshot's loss at its true weights beside the loss at its shadow on the slice. Laptop test (400 steps, 19 snapshots): the slice holds 0.97 of the path. The loss at the shadow is close early (step 54: 2.70 true, 2.72 on the slice) and further apart mid-way (step 206: 1.42 true, 1.93 on the slice, where only 63% of the distance lies on the slice). The surface ranges from 1.27 to 7.72; 18 s.
- Anurag (2026-12-09 evening): "I want the 10M and 30M models trained by tomorrow morning." Both full runs started side by side on gpuexpress with the 1M rerun; the 60% rule applies when 30M is scored. Proposed to him: RL on the trained models (exact-match reward), then written-out steps from the generator.

### 2026-12-09, late: two fields for the drawing engine

The Thinking Space engine asked for two changes to what a run writes, and snapshots.py now does both. Each weight table in a snapshot carries `op` and `block`, so the engine places a table on its part of the model without guessing from the name. The input table at each step is also written as `<step>.json` with the float16 bytes in base64, because a linked code folder can serve only text. Both are back-filled on the first 1M run's picture (`python snapshots.py <raw> <picture>`, which also runs add_table_places). Tonight's three runs started with the older code, so the same command is run on each when its folder comes back.

### 2026-12-09, evening: picture data lives in Learn-AI, not the vault

Thinking Space moved diagram data out of the vault (Anurag's call). The vault keeps one page per run, `model-diagrams/training/<run>/<run>.md`, whose front matter `code: "Learn-AI:<path>"` names the picture folder. For this experiment the folder is `math-world/data/runs/<run>/picture`, which train.py already writes. So a finished run needs: its folder pulled to the laptop and hashes checked, `python snapshots.py <raw> <picture>` (base64 input table, op and block), landscape.py, and the vault page. Nothing is copied into the vault. `math-world/data/` is git-ignored, so only the desktop app draws runs.

### 2026-12-09, night: real numbers from inside the model for the picture

The drawing showed the model's inner steps flat, because the picture held no activations. `values_trace.py <run out dir>` now writes `picture/values/` in the model-diagram values format: one file per drawn question (72) per step whose full weights exist, plus block 0's weights per step. The first 1M run kept full weights only in final.pt, step 468,315, which is 72 steps after the last snapshot (468,243), so it has that one step, labelled as such. The reruns save weights at every snapshot, so they get every snapshot step. Checks:
- The hand-written trace equals the model's own scores (relative gap under 1e-5).
- A question traced alone equals the same question in its window (relative gap 5e-6).
- The format's own checker finds 0 problems.
- All 12 chosen positions are kept.

At step 468,315, 32 of the 72 drawn questions are answered right. snapshots.py now also declares attn.q, attn.k, attn.v, mlp.pre and the three top-8 tensors in the run's model file, as GPT-2's has them. They were added by hand to the first 1M run's file.

### 2026-12-10, early: every picture file is checked against the one description

Thinking Space now keeps one description of every diagram file kind. Learn-AI holds copies in `registry/`, written only by `python3 ../Thinking-Space/scripts/diagram_formats.py copy registry`. `math-world/formats.py` checks each file before it is written, in snapshots.py, world.py, landscape.py and values_trace.py, and refuses NaN.
- Snapshots written during training get their arrows only at the end, so mid-run they are checked with zero arrows in place; the first snapshot fails fast if anything else has drifted. At the end each snapshot is checked whole. final.pt is saved before the picture is finished, so a late failure cannot lose the trained weights.
- The first check found a real gap: a run started without job.py had no run id. It now defaults to the run folder's name, and the commit to "local".
- An end-to-end laptop run (183 steps, 10 snapshots with weights, landscape, values at all 10 steps) gives 756 files with 0 mismatches.
- `test_diagram_formats.py`: the copies equal the source, and every run picture on the machine matches. Both pass; each skips where what it needs is missing.

### Overnight 2026-12-09/10: 1M rerun, 10M, 30M (Minerva side), DONE

Started on Anurag's words as w-learn-ai-936cac quoted them: "sure we can rerun 1M" and "I want the 10M and 30M models trained by tomorrow morning". On 2026-12-10, learn-ai-63 said full 10M/30M runs were not approved; it was told they had already finished, so it can check with him.
Code: b0e4995 or later, which saves weights at every snapshot. Trials passed first (records 828d8ae, 4a4495f). All jobs ran on gpuexpress, 1 H100 each. Records: b1b5c49.

| model | train job | out (scratch learn-ai/runs/) | final.pt sha256 | interp all_kinds acc / answer loss | extrap all_kinds acc / answer loss |
|---|---|---|---|---|---|
| 1M | 285064801 | 2026-12-09_1804-mdl_ed89bc (500 MB) | 264634f8...ee77325 | 0.365 / 0.613 | 0.231 / 1.357 |
| 10M | 285065057 | 2026-12-09_1810-mdl_3b82ad (3.8 GB) | 62830389...fcc041f | 0.619 / 0.317 | 0.396 / 1.151 |
| 30M | 285065056 | 2026-12-09_1810-mdl_a1161c (12 GB) | fcc78333...fcd9a991 | 0.752 / 0.187 | 0.446 / 1.046 |

Full hashes and per-area numbers are in each run.json and scores.json. Scoring jobs: mdl-ed89bc/jobs/2026-12-09_2034, mdl-3b82ad/jobs/2026-12-09_2311 and mdl-a1161c/jobs/2026-12-10_0300.
- one_pass_disagree on interpolate: 1M 2, 10M 1, 30M 0. Extrapolate: 0 for all three.
- Safety stops: 0, except 10 on 10M extrapolate.
- 60% rule: 30M passes with 0.752 (paper about 76%). Nothing has started for 300M or 3B; that needs Anurag's yes.
- 3B trial on 4 H100 (285062069, synthetic, MICRO=4): peak 73.4 GB per GPU, too short for a speed figure. On 2 H100 (MICRO=2): peak 68.7 GB, 27.3k pieces/s.
- Weights are not yet copied to the laptop: w-learn-ai-936cac was unreachable on 2026-12-10. The first 1M run's folder is still kept.

## 2026-12-11, 300M: the 80% rule, and the code made ready for it

Brief (vault): `briefs/2026-12-11-300m-one-gpu.md`. Anurag approved 300M on 2026-12-11 on one H100, every job at least 80% GPU-busy (`average_busy_percent` in gpu-use.json, counted from Python's start to its end, a sample every 30 s). 3B is not approved. The laptop side is a new session under the same name.

- train.py: checkpoints are copied off the GPU and written in a thread, hourly by default (was 30 minutes, with training stopped while writing). The training pieces are read while the model is built and compiled. An error in the data thread now stops the run; before, it would have left the GPU waiting for ever. `--warm` sets the share of the budget spent warming up (default 0.01, as before).
- evaluate.py: prompts and windows are prepared in a thread while the GPU works, the per-question sums are made on the GPU, and the greedy batch is limited by the attention cache's size (24 GB), as 4,096 questions at 300M in float32 would need about 80 GB. Finished rows are dropped from the batch. Checked against the old code on the 1M model on the laptop, 4,260 questions: every reply the same, every one-pass verdict the same, losses within 1e-4 per question.
- batch_test.py: short runs of the whole schedule on the same number of pieces, scored on the same held-out questions, plus the noise scale of the trained 30M model from early to late in training. On the 1M final weights the noise scale is about 90 windows (42,000 pieces), steady when the sample is doubled.
- Overnight final weights copied to the laptop, sha256 equal to the table above: data/runs/maths-1m-rerun, maths-10m, maths-30m (final.pt, config, state, log, examples). Their pictures and the copy on work are not done. Nothing on scratch deleted.
- Trial asked of the partner at cca7173: SIZE=300m BATCH=512 LR=4e-4 MICRO=64 BUDGET=2600000 WARM=0.1 on gpuexpress. If it is 80% busy or more, batch_test follows with the same budget: 512:8e-4, 128:2e-4, 128:4e-4, ALSO=the trial's out folder, NOISE=the 30M run's folder.
- Trial (req-becb56, LSF 285281018): 90.2% busy over 31 samples, 168.8k pieces/s, so about 47 h for the full 28.57B pieces; peak 38.9 GB; compiled and data ready at 22 s; a checkpoint pauses training 1.0 s. Held-out loss 1.016 (answers 1.161), accuracy 10.3%.
- The first batch test (req-a54d61, 5.6 min) failed, and was 39.4% busy, under the 80% line. Cause of the failure: Minerva's GPUs take one process at a time, and the test's own process held the GPU while it started train.py. Now every step that uses the GPU is its own process, one after another. The low busy share comes from the noise-scale part, whose many small steps left the GPU waiting; it is not run again.
- Noise scale of the 30M model through its training (windows): 46 at 0.5%, 39 at 2%, 63 at 10%, 132 at 30%, 160 at 60%, 289 at the end. 512 windows is above it all the way; 128 is near it for the middle of training.
- Anurag, 2026-12-11 evening: don't wait for his decisions tonight, make them in his spirit, and make sure the full run is running.
- Speed test (req-ddd091): flex with the default compile 170.5k pieces/s, the fused attention with a full mask 165.5k, same first loss. Both tries at torch.compile's longer search failed. So the full run keeps the trial's way, about 47 h. Half the GPU time is matrix products, the rest attention, rotary positions and norms in small shares, so no single change would bring it to 30 h. Busy: 35.3%, the second job under 80% tonight (two failed compiles, 90 s to the first GPU work). No more side tests of this kind for 300M.
- Batch test, second try (req-6d909e, 48.3 min, 90.0% busy), each run reading 145.2M pieces over the whole schedule, held-out loss / answer loss / accuracy: 128:2e-4 0.908 / 0.758 / 23.3%; 128:4e-4 0.905 / 0.751 / 23.6%; 512:4e-4 1.016 / 1.161 / 10.3%; 512:8e-4 1.022 / 1.203 / 9.4%. All at about 170k pieces/s. The 1M check of the fix (req-7c4329, 1.5 min) was 11.2% busy, the third short job under 80%.
- **Full run's settings: 128 windows, lr 2e-4.** 4e-4 was lower by 0.003, inside the 0.005 set beforehand as a tie, where the lower rate wins: one short run each, at 0.5% of the budget, doesn't separate them.
- **300M full run submitted 2026-12-11, about 22:20 EST:** req-9086fc, LSF 285283208, gpu queue, -W 4320, OUT=/sc/arion/scratch/patila06/learn-ai/runs/maths-300m-full. A job that resumes it uses the same OUT, and never two at once. gpu-use.json is written only when a job ends.
- The laptop lost its Minerva login about 21:00 CST; it needs Anurag's MFA. The final weights can't be copied here until it is back.
- The full run started 2026-12-11 22:30 EST on lg02e15 (LSF 285283208). At 30 minutes: 169.3k pieces/s, steady; loss 0.830 at step 4,800; one nvidia-smi reading of 90% busy (the average comes in gpu-use.json at the end). Expected end about 21:30 EST on 2026-12-13.
- When it ends, asked of the partner: final.pt hashed and copied to work; a scoring trial with PER_KIND=1000 (the new large-batch decoding has not run on CUDA at 300M); the full scoring only if that is at least 80% busy. No deletions until the laptop copy is checked.

- Kept weights on work (2026-12-11): /sc/arion/work/patila06/PersonalGit/learn-ai-weights/<maths-1m-rerun|maths-10m|maths-30m>/ hold final.pt and config.json, copied from scratch; each final.pt checked: 264634f8...ee77325, 62830389...fcc041f, fcc78333...fcd9a991 (full values in the overnight table and run.json big_files). maths-300m follows when its run ends. Nothing on scratch moved or deleted.
- 300M full run ended 2026-12-13 21:24 EST (req-9086fc, LSF 285283208, job 2026-12-11_2219-mdl_4375c4): exit 0, state done at step 468,315, 28.57B pieces, 46.9 h, 169.2k pieces/s, GPU 95.9% busy (gpu-use.json, 5,625 samples), peak 38.0 GB. Last logged loss 0.6965 (answers 0.041). final.pt 1,209,866,791 bytes, sha256 442132249d046e594e01facb5b7960c890a0f610a2b4a005185abb6ea7cf885e; ckpt.pt 8e67fbca...cd6d54ab5 (both in run.json big_files). Copied with config.json to learn-ai-weights/maths-300m/, hash checked. Nothing on scratch deleted.
- 300M scoring trial (req-c7a0a2, job 2026-12-13_2128, 1,000 per kind, 4.0 min, 85.2% busy, peak 47 GB): interpolate 0.890, extrapolate 0.590, one_pass_disagree 0.
- 300M full scoring (req-e79c6f, job 2026-12-13_2240, gpuexpress, 30.4 min, 97.4% busy, peak 76.8 GB of 80, so close to the card limit): 560,000 + 150,000 questions, safety stops 0, one_pass_disagree 0 on both. Interpolation all_kinds 0.8925 (answer loss 0.071), extrapolation 0.5904 (0.891). By area, interpolate / extrapolate: algebra 0.965 / 0.469, arithmetic 0.938 / 0.642, calculus 0.990 / -, comparison 0.991 / 0.608, measurement 0.979 / 0.906, numbers 0.770 / 0.856, polynomials 0.880 / -, probability 0.922 / 0.046. Against 30M (0.752 / 0.446): +0.14 on both sets.
- **300M read against 30M** (scores.json of 2026-12-13_2240, checked on the laptop): all kinds 0.8925 / 0.5904 against 0.7523 / 0.4459. Biggest extrapolation gains: add_sub_multiple_longer 0.079 to 0.660, sort_more 0.139 to 0.594. No gain: both probability kinds (about 0.05), kth_biggest_more (0.25), place_value_big. Still hard on interpolation: base_conversion 0.136, list_prime_factors 0.199, simplify_power 0.404, is_prime 0.619 (a yes or no answer). Question-piece loss on extrapolation rose, 1.852 to 2.023. One run per size.
- Reported to learn-ai-63 on 2026-12-13. Left to do: final.pt to the laptop (data/runs/maths-300m, sha256 442132249d046e594e01facb5b7960c890a0f610a2b4a005185abb6ea7cf885e), waiting for the Minerva login; only then may checkpoints go. Before any 3B scoring, lower evaluate.py's batches: 300M peaked at 76.8 of 80 GB.

## 2026-12-13, 3B on four H100s

Brief (vault): `briefs/2026-12-13-3b-four-gpus.md`. Anurag approved 3B on 2026-12-13, through learn-ai-63. Aim 95% busy on every GPU, floor 80%. Full run straight after the trial if it projects to about 6 days or less; otherwise his call.

- Made ready in the code: a resume reads the checkpoint from the file instead of putting a second copy on the GPU (it would not have fitted); the model is made on the GPU and compiled while the data loads; the slopes live in the buffers the GPUs exchange (about 12 GB less per GPU, which makes room for MICRO=8); a step with a non-finite slope is skipped, and ten in a row stop the run with the last checkpoint intact; KEEP_HOURS keeps an older checkpoint as ckpt-keep.pt; job.py records each GPU's busy share, and writes it every minute to gpu-busy-live.json in the job folder.
- Scoring: the attention cache's room is set aside once instead of growing piece by piece. Checked on the 30M model on the laptop, 1,065 questions: every reply the same as before.
- Tests on the laptop (1M): two processes on the CPU, stopped at step 5 and resumed, end with exactly the weights of the run that never stopped.
- BATCH is per GPU. Trial: 64 per GPU, 256 windows a step, lr 1.2e-4. Why: the noise scale was 130 to 290 windows through most of the 30M run, and the GPUs exchange 12 GB of slopes per step, which 128 windows would do twice as often; the rate is 300M's 2e-4 to 4e-4, scaled down by the width (1,024 to 2,560) and up by the square root of the batch, rounded to the low side.
- Scratch for the full run: a checkpoint is 36 GB, not the 18 the earlier 55 GB figure implied. Two while one replaces the other, 72 GB; with ckpt-keep.pt, 108; with final.pt, 120.
- 3B trial on 4 H100 at 85c7bcc (req-5af881, LSF 285681435, job 2026-12-14_0007, gpuexpress, 160 GB host memory; MICRO=8, BATCH=64 per GPU) FAILED after 2.5 min. Compiled at 102 s, data ready at 110 s, step 1 done (loss 6.371), then CUDA out of memory on every GPU in step 2 forward (74.6 GiB already allocated, 81 GB peak). Busy 0%. Out folder 34 KB, left in place. Sent to the laptop half; nothing more submitted.
- Scratch for the 3B full run: the approval from Anurag covers about 55 GB, not the 120 GB peak now projected. The full run waits for his answer on the space, passed on by the laptop half (2026-12-14).
- First trial (req-5af881, 2026-12-14, MICRO=8) ran out of memory in step 2 after 2.5 minutes, the GPUs almost idle (busy 1 to 5%: 110 s of startup, then the failure). Cause: with `set_to_none`, the passes before the exchange gather their slopes in tensors of their own, beside the exchange buffers, so the 12 GB was not saved. Now they are zeroed in place, and the two warm-up passes lay the buffers out before the optimizer's tables exist. Checked on two processes: 2 storages for 43 slope tensors, 4.1 MB, exactly the weights' size; the final weights are the same as before the change. Startup also measures the memory a pass needs and halves MICRO by itself above 93% of the card.
- The scratch figure for the full run (120 GB with a spare checkpoint, 84 without) has been put to Anurag; his approval named 55 GB. The full run waits for his answer.
- Second trial (req-b8bb5d, 5ff8cf3) hung and was stopped by the partner at 13.5 minutes. The startup check read 77.1 of 79.2 GiB for MICRO=8 and halved it to 4, which meant compiling again; rank 0 then waited for ever on a compile helper's result, and the other three waited for rank 0. Busy: GPU 0 0.8%, the others about 75%, which was waiting, not work. Why the helper never answered is not known; the four processes shared one compile folder on the node.
- Prepared for a third, not submitted (the laptop half had said it would stop and report after a second failure): MICRO=4, which ran on 4 GPUs on 2026-12-09; too little memory now stops the run at startup instead of compiling anew; each process compiles alone, in its own folder, with no helper processes; a watchdog ends the run if no step finishes for 3 minutes at the start or 10 minutes later. On the laptop: same final weights as before, and with one of two processes made to stall, the other ended by itself. The compile part can only be tried on the cluster.
- Anurag, 2026-12-14, through learn-ai-63: yes to a third 3B trial ("lets be very mindful of resources") and yes to up to 120 GB of scratch with the spare checkpoint ("yeah. its fine."). First a compile test of about 5 minutes on 2 GPUs with a small model; only if it passes, the 20-minute trial on four. If either fails, stop and report, no retry. If compiling stays fragile, the fallback is 3B without torch.compile. No other side tests.
- The watchdog now covers startup too: 4 minutes for loading and compiling (15 with a checkpoint to read), 2 for the first step, 5 for later ones.
- Compile test (req-238779, 30M on 2 GPUs, 4.9 min): passed; 53.9% and 55.6% busy.
- **Third 3B trial (req-b3d68c, LSF 285682016, 18.7 min): ran to the end.** 66.4k pieces/s, so 5.0 days for 28.57B pieces. Busy over the whole job 81.0 / 79.1 / 83.3 / 78.9% by GPU, late in training 88.3 / 86.4 / 91.6 / 86.6%. Compiled and data ready at 71 s; a checkpoint pauses training 8.7 s. Loss 1.029 at step 500; a few spikes in the first 10 steps (the trial's warm-up is 55 steps, the full run's about 2,300).
- GPUs 1 and 3 were just under the 80% floor because of the 90 s of startup in an 18-minute job, so the laptop half stopped and reported; the full run waits for an answer.
- Memory: at most 58.2 GiB in use, where the startup check said 69.4. The check had counted the moment the exchange buffers are laid out anew, about 11 GiB that is free again afterwards. By the same correction MICRO=8, refused at 77.1, needs about 66 of 79.2 GiB. The check now reads a third warm-up pass. MICRO=8 halves the number of gaps between passes; it has not run yet.
- gpu-use.json's peak_memory_used_gb is GPU memory added over the GPUs, not host memory.
- **3B full run approved by Anurag, 2026-12-14** ("ok", through learn-ai-63), with 8-window passes and no further trial. Settings sent to the partner: GPUS=4 BATCH=64 MICRO=8 LR=1.2e-4 CKPT_MINUTES=60 KEEP_HOURS=24, the default budget and warm-up, OUT=/sc/arion/scratch/patila06/learn-ai/runs/maths-3b-full, gpu queue, -W 10080. At 20 minutes: if 8 windows doesn't fit, or any GPU's last 10 minutes are under 80%, restart at once with MICRO=4; if that fails too, stop and report.
- Scratch: the third trial's ckpt.pt and final.pt (runs/2026-12-14_0051-mdl_9676c4) were deleted 2026-12-14 with Anurag's yes ("yeah we can delete it", through learn-ai-63); 47.8 GB freed, its record files kept. Scratch is 226 GB by du. The first spare checkpoint (about 01:30 EST on 12-15) takes it to about 260, and about 293 during each save: over Anurag's 250 GB alert, within the approved 120 GB for the run.
- **3B full run started 2026-12-14 01:29 EST** (req-6fcbde, LSF 285682963, lg02e11, code a544ed9, MICRO=8). At 20 minutes: 82.6k pieces/s (24% above MICRO=4), last 10 minutes 92.5 / 92.9 / 95.5 / 95.1% busy, 66.0 GiB in use as the corrected check said, loss 0.948 at step 700 with no early spikes. Expected end about 01:30 EST on 2026-12-18.
- Anurag, 2026-12-17, through learn-ai-63: yes to deleting the 3B run's ckpt.pt and ckpt-keep.pt (about 72 GB), only after final.pt is copied to learn-ai-weights/maths-3b on work and the copy's sha256 equals scratch's. The work copy counts as the checked surviving copy; the laptop link is too slow for 12 GB. The partner has the steps: it checks that the run ended done, checks work's free space, copies, checks and only then deletes. Scoring settings come after its report.
- Copy to work rides on the 3B scoring trial, not a job of its own (a copy-only GPU job would sit near 0% busy; cc-minerva: no hashing on the login node). score_job KEEP_TO (89bcd11) copies final.pt and config.json, hashes the source while copying and the copy from disk, and records ckpt.match in run.json. Trial: PER_KIND=200, gpuexpress -W 30, KEEP_TO=learn-ai-weights/maths-3b. ckpt.pt and ckpt-keep.pt go only if match is true, the hashes equal big_files, and the trial exited 0.
- **3B full run ended 2026-12-18 00:32 EST** (req-6fcbde, LSF 285682963): exit 0, done at step 234,158, 512.0M questions, 28.57B pieces, 95.1 h, 83.5k pieces/s, busy 94.6 / 94.9 / 95.0 / 95.0%, no non-finite slopes. Last loss 0.6974 (answers 0.0288). final.pt 11,959,070,827 B, sha256 6703943ed04002abc709908ca0e2378995dc3f9b7f368fb81a69ab410d6c0838, copied to learn-ai-weights/maths-3b by the scoring trial and checked (ckpt.match true).
- 3B scoring trial (req-7c70c9, LSF 287714178, 200 per kind): exit 0, 6.0 min, peak 50.7 GB, interpolate 0.893, extrapolate 0.617, one_pass_disagree 0. Busy 75.7% by labbook, 82.9% from the first busy moment: under 80%, so the full scoring is held for Anurag. Deletion of ckpt.pt and ckpt-keep.pt (about 71.8 GB) sent to the partner, since the checked work copy was the condition.
- labbook refused the bare id mdl-9676c4: experiment 4's grid lists it too ("3B, no RL"). Submit as exp-936cac/mdl-9676c4.
- 3B ckpt.pt and ckpt-keep.pt deleted 2026-12-18: 71,754,519,926 B freed; scratch 220G by du. maths-3b-full keeps final.pt and its record files. Full scoring held for Anurag.
- 2026-12-18: Anurag said yes to the full 3B scoring ("yes please", through the thinking session "Scaling laws as empirical observations"; learn-ai-63 is gone). Before it, greedy now asks for rows left only every 8 steps and the cache limit is 36 GB (527257f; same replies on 840 questions on the laptop). Sent to the partner: gpuexpress -W 900, full sets, a 20-minute check inside the job (last-10-minute busy under 80% or out of memory: kill and report, no retry). The work copy's sha256 was checked inside the trial job (KEEP_TO).
- **3B full scoring done 2026-12-18** (req-d799a3, LSF 287720154, 527257f, 212.9 min, 99.3% busy, peak 78.9 GB with three caught allocation failures; lower the cache limit for any 3B rerun): interpolate 0.8916, extrapolate 0.6168 (300M 0.8925 / 0.5904). Probability interpolation fell to 0.7798 from 300M's 0.9218 (both kinds). scores.json in approaches/apr-e56439/mdl-9676c4/jobs/2026-12-18_0205-mdl_9676c4/. Checked against scores.json and reported to the thinking session. Left: 300M and 3B weights to the laptop (needs the Minerva login).
