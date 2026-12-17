# Notes: experiment 4 (exp-bceb77)

## Outside test sets (2026-12-17)

Questions written by other people, put into DeepMind's notation, to check whether anything RL teaches carries beyond DeepMind's templates. Built by `math-world/outside_test.py`, from Hugging Face only. No model has been scored on them yet.

### Candidates

"Words outside" is the share of words (letter runs of two or more) with no piece of their own in our menu, so spelled letter by letter. Pieces are per question, without the answer, on the raw text with LaTeX commands removed. Downloads are Hugging Face's count for the last 30 days, read 2026-12-17, for the copy named.

| set | what it is | size | licence | answers | closeness to DeepMind's areas | words outside | pieces | over 187 pieces | downloads |
|---|---|---|---|---|---|---|---|---|---|
| **MATH, levels 1-2, four subjects** (EleutherAI/hendrycks_math) | the easiest competition problems | 2,181 of 12,500 | MIT | LaTeX, in a box | close: algebra, number theory, probability, arithmetic, polynomials | 50% | 106 | 13% | 320,312 (all of MATH) |
| MATH, all | competition problems, levels 1-5, seven subjects | 12,500 | MIT | LaTeX, in a box | partly; geometry and precalculus are not DeepMind's | 54% | 166 | 26% | 320,312 |
| **SVAMP** (ChilleD/SVAMP) | short stories with one or two steps of arithmetic, and the equation for each | 1,000 | MIT | a number | arithmetic only, easy numbers | 69% | 144 | 14% | 36,712 |
| ASDiv (EleutherAI/asdiv) | primary-school stories | 2,305 | CC BY-NC 4.0 | a number and a unit, `9 (apples)` | mostly arithmetic | 66% | 138 | 17% | 20,483 |
| MAWPS (MU-NLPC/Calc-mawps) | stories gathered from websites | 2,649 in this copy | MIT | a number | arithmetic; other papers report many near-duplicates | 80% | 101 | 1% | 16,844 |
| GSM8K, test (openai/gsm8k) | stories with 2 to 8 steps | 1,319 | MIT | worked steps, then a number | arithmetic in long chains, meant for worked steps | 66% | 209 | 54% | 1,857,289 |
| GSM-Symbolic, main (apple/GSM-Symbolic) | GSM8K stories with names and numbers changed | 5,000 | CC BY-NC-ND 4.0, which doesn't allow sharing changed copies | as GSM8K | as GSM8K | 66% | 211 | 53% | 12,209 |
| GPT-3 arithmetic (EleutherAI/arithmetic) | "What is 98 plus 45?" | 20,000 | none stated | a number | the same as DeepMind's arithmetic, in wording too | 0% | 15 | 0% | 4,696 |
| OMEGA (allenai/omega-explorative, -compositional, -transformative) | generated problems made to test generalisation, 2025 | not measured | MIT | not checked | from its paper: geometry, number theory, algebra, combinatorics, logic, puzzles; aimed at far larger models | not measured | not measured | not measured | 12,028 / 1,584 / 9,300 |

### Choice

- **Main: MATH easy.** The only candidate covering most of DeepMind's areas with wording of its own. 353 of its 1,819 questions use only words in our menu, so they can be scored apart from the rest.
- **Easier: SVAMP, with its sums also written bare** (`svamp_bare`, "Calculate 290/2."), line for line. Right on the bare sum and wrong on the story means the model can't read it. Wrong on both means it can't do the sum.
- Not chosen: GSM8K and GSM-Symbolic need chains of steps, and our models answer without worked steps; over half their questions are longer than anything trained. ASDiv and GSM-Symbolic have tighter licences. GPT-3 arithmetic isn't outside our wording.

### Files

In `math-world/data/new_tests/outside/` (not in git, on the laptop; the script rebuilds them byte for byte from the pinned versions). Fields: question, answer, kind, area, source. Kinds start with the DeepMind area, as `evaluate.py` groups them.

| file | id | questions | dropped | pieces per question with answer: mean, median, longest | over 187 | words outside | sha256 |
|---|---|---|---|---|---|---|---|
| math_easy.jsonl | dat-3e81c4 | 1,819 | 362 of 2,181 (16.6%) | 80.6, 56, 493 | 143 | 45% | 5550aec9 |
| svamp.jsonl | dat-a96d02 | 999 | 1 of 1,000 (0.1%) | 146.7, 140, 293 | 147 | 69% | 322b81a4 |
| svamp_bare.jsonl | dat-71fb5e | 999 | the same 1 | 12.6, 11, 25 | 0 | 0% | 41a17657 |

- Built with Python 3.13.11, sympy 1.14.0, pyarrow 26.0.1, mpmath 1.3.0. To rebuild: `python outside_test.py <download dir> data/new_tests/outside --fetch`, then compare the sha256s.
- DeepMind's average is 53.8 pieces and its longest question 187 (experiment 3 notes). The window is 512; every file fits. `<name>.sidecar.jsonl` holds, line for line, the original question and answer, the piece counts, the words outside the menu, and `longer_than_trained` for the questions over 187. `dropped.jsonl` holds each dropped question and its reason; `report.json` the counts.
- 47% of math_easy's question pieces, and 66% of svamp's, are letters spelling words the menu doesn't have.
- math_easy by nearest area: algebra 616, numbers 442, arithmetic 401, probability 239 (mostly counting, which DeepMind doesn't have), polynomials 95, measurement 15, comparison 11, calculus 0. The area comes from keyword rules with the MATH subject as fallback, so it is approximate; the subject is in the kind and the source.

### What was converted

- LaTeX to DeepMind's signs: `\frac{a}{b}` to `a/b`, `^` to `**`, `\sqrt` to `sqrt()`, products written out with `*`, `62_7` to `62 (base 7)`, `\binom` to `(8 choose 2)`, mixed numbers to single fractions, commas in large numbers removed.
- `$6` became `6 dollars` and `%` became `percent`, as the menu has neither sign. Quote marks were removed. Semicolons became commas.
- The menu has no piece for the capitals B, J, K, N, O, Q, U, V, X, Y and Z, so they became small letters ("johnny"). A question where this would merge two names was dropped.
- Answers: units, degree signs, `$` and `%` removed; `18.90` to `18.9`; lists sorted from the smallest; yes and no to True and False; expressions printed by sympy, the form of DeepMind's answers, with products kept when the question asks to factor.
- 86 math_easy answers are fractions or decimals where the question doesn't say which form it wants, so an exact match can mark an equal value wrong.

### What was dropped from math_easy

Signs DeepMind doesn't have, such as logs, absolute value and made-up operations (127); needs a picture (126); tables, matrices and lined-up equations (30); letters standing for digits (20); the answer is a word (14); LaTeX the converter couldn't read (10); the answer is a point or an interval (9); asks for a mixed number or scientific notation (6); letters naming points or words (6); complex numbers (5); words inside a formula (4); no DeepMind form for the answer (2); longer than the window (2); names merged by the small letters (1). SVAMP's one drop has an equation that gives 5 and an answer of 1.

### Checks

- 273 math_easy questions are bare sums or single equations; each converted question was worked out by computer and compared with its answer. 269 agreed at once, and the other 4 are right by hand (two powers of negative numbers with a cube root in them, a rounding difference, a ratio). The word problems were checked by reading samples, about 170 of them, not one by one.
- SVAMP: every equation was worked out exactly and gives the answer.
- Overlap: every question was looked up, as exact text, in all 111,999,888 training questions. math_easy has 3 that occur there (the greatest common divisor of 39 and 91, the least common multiple of 14 and 21, the greatest common factor of 32 and 48), svamp 0, svamp_bare 37. The 3 were left in.
- Both sets are public and old, which doesn't matter for our models, as they were trained only on DeepMind's text.

## The RL trainer, sampling and pass@k scoring (w-learn-ai-bceb77-rl, 2026-12-17)

Code in `math-world/rl/`. On the laptop, run with `DYLD_LIBRARY_PATH` unset and `.venv-train/bin/python`.

| file | what it does |
|---|---|
| `problems.py` | where problems come from (`standin`: DeepMind's training files, easy, medium and hard as levels 1 to 3; `zone`: the fixed generator), the level rule, and the batch made ahead while the GPU works. Refuses the held-out kinds and their longer forms, and drops any question in DeepMind's two test sets or in a set given with `--exclude` |
| `sample.py` | k answers per question in one batch, prompts of any length together (padded on the left), each prompt read once and its cache copied k times |
| `grpo.py` | the trainer. Saves `ckpt.pt` (resumes from it), `final.pt` (loads in evaluate.py) and `rl_log.jsonl` (one line a step) |
| `score.py` | greedy and pass@1, 4, 16, 64 per kind, for one or more models, on DeepMind's two sets or any jsonl. Also counts questions gained and lost against the first model, and `new`: right on the first try where the first model was never right in 64 |
| `test_rl.py` | checks, about half a minute |

### Choices made here, open to change

- Loss: averaged over an attempt's answer pieces (with `<end>`), then over attempts, as in the GRPO paper. Clip 0.2, KL weight 0.02, slopes cut at length 1, temperature 1.
- The KL is worked out over the whole menu at each answer place, only on the groups kept.
- pass@k for k below 64 is the average over every choice of k of the 64 answers.
- A level moves after 256 problems at it: up above 70% right, down below 30%.
- `model.py` has one change: decoding with the cache now accepts a mask, for prompts of unequal length. Without a mask it computes what it did before.

### Checks that passed

- Greedy replies equal evaluate.py's on 2,000 of 2,000 interpolation questions (1M model).
- Over 20,000 draws, first pieces come out at the model's own shares (largest gap 0.003).
- Padded and unpadded log shares agree; groups all right or all wrong give no slope; pass@k equals counting every choice; a stopped run resumes with its levels.

### Laptop test: 1M model, add_sub_multiple at train-easy, level held, 300 steps

256 problems a step, 16 attempts, learning rate 3e-5, 298 s. Averages over 30 steps:

| steps | reward | skipped, all right | skipped, all wrong | KL to start | spread of shares (entropy) |
|---|---|---|---|---|---|
| 1-30 | 0.379 | 2 | 31 | 0.27 | 0.48 |
| 31-60 | 0.463 | 8 | 32 | 0.38 | 0.38 |
| 61-90 | 0.507 | 18 | 31 | 0.41 | 0.35 |
| 91-120 | 0.539 | 25 | 31 | 0.43 | 0.33 |
| 121-150 | 0.560 | 35 | 32 | 0.44 | 0.31 |
| 151-180 | 0.575 | 42 | 33 | 0.47 | 0.30 |
| 181-210 | 0.586 | 48 | 34 | 0.46 | 0.29 |
| 211-240 | 0.596 | 55 | 32 | 0.47 | 0.30 |
| 241-270 | 0.610 | 61 | 31 | 0.48 | 0.30 |
| 271-300 | 0.623 | 64 | 30 | 0.49 | 0.29 |

Step 1 was 0.200. No NaN. The slope's length grew from about 10 to 73, so every step was cut to length 1; worth watching on a real run. Of three rates tried for 30 steps, 1e-4 reached 0.37 and 3e-4 fell back to 0.19, with 3e-5 best at 0.45.

Scored on questions not trained on (`rl_laptop_test/`):

| questions | model | greedy | pass@1 | pass@4 | pass@16 | pass@64 |
|---|---|---|---|---|---|---|
| fresh, the trained level (1,500) | start | 0.287 | 0.220 | 0.542 | 0.846 | 0.970 |
| | RL | 0.661 | 0.611 | 0.786 | 0.880 | 0.927 |
| fresh, one level harder (1,500) | start | 0.095 | 0.075 | 0.245 | 0.579 | 0.883 |
| | RL | 0.189 | 0.166 | 0.289 | 0.396 | 0.498 |
| interpolate, same kind (300) | start | 0.050 | 0.035 | 0.128 | 0.382 | 0.747 |
| | RL | 0.033 | 0.042 | 0.107 | 0.205 | 0.323 |
| extrapolate, longer form (300) | start | 0.010 | 0.008 | 0.029 | 0.098 | 0.257 |
| | RL | 0.003 | 0.007 | 0.023 | 0.067 | 0.157 |

This small test looks like sharpening. At the trained level the RL model's first try (0.661) falls between the starting model's best of 4 and best of 16, and only 20 of the 1,500 were right on the first try where the starting model never was. Best of 64 went down everywhere, most on harder questions. It is one run, one kind and the smallest model.

### With the real generator (`--source zone`, before its session called it ready)

A 25-step run on all five kinds with levels free worked, and every question tried could be read with the menu. Share right for the 30M model, 120 problems a level, 16 attempts each:

| kind | level 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| add_sub_multiple | 1.00 | 1.00 | 1.00 | 0.95 | 0.83 | 0.59 | 0.38 | 0.19 |
| mul_div_multiple | 0.99 | 0.99 | 0.92 | 0.93 | 0.74 | 0.78 | 0.74 | 0.62 |
| sort | 1.00 | 0.99 | 0.97 | 0.97 | 0.98 | 0.87 | 0.91 | |
| probability, level set | 1.00 | 0.99 | 0.99 | 0.96 | 0.94 | | | |
| probability, sequence | 1.00 | 0.98 | 0.95 | 0.95 | 0.94 | | | |

So sort and both probability kinds never come down into the 30 to 70% band for the 30M model: about four in five of their groups would be skipped even at the top level.

Checked again once the generator was called ready: 400 problems at each of its 33 levels and all 30,000 questions of `data/new_tests/all.jsonl` can be read with the menu, and none of the 13,200 problems is in a test set. Longest training answer 31 pieces (the trainer allows 48), longest test answer 77 (the scorer allows 100). A 10-step run with `--exclude data/new_tests/all.jsonl` worked. w-learn-ai-bceb77-gen says sort and probability can't go harder by size without reaching the extrapolation set; a harder mix (such as sorting only fractions and decimals) is possible, and is Anurag's decision.

A first look at the 30M starting model on the new test set, 40 questions a kind and 16 answers each, so rough. Greedy:

- Further out: sort 0.00, both probability kinds 0.00 and 0.03, add_sub_multiple 0.00, mul_div_multiple 0.03. Best of 16 is at most 0.08.
- Held-out kinds with little room to improve: round_number 1.00 and its big form 1.00, closest 0.95 and its longer form 0.98, kth_biggest 0.95.
- Held-out kinds with room: polynomial_roots 0.65 and its big form 0.23, mixed 0.80 and its longer form 0.18, kth_biggest_more 0.25.

### What a 30M run would cost (an estimate; nothing has run on an H100)

- Laptop, 1,024 problems of 16 attempts, about 310 groups kept: sampling 3.4 to 30 s (others were using the laptop), update 18 to 43 s.
- H100: about 0.4 to 0.7 hours per 1,000 steps. The update (0.7 to 1.3 s a step) is worked out from experiment 3's measured 0.95M pieces/s, allowing for half that without compiling. Sampling (0.6 to 1 s) is a guess.
- GPU busy share: not measured. Making problems overlaps with the GPU's work, and work between GPU calls is about 0.03 s a step on the laptop, so nothing seen so far rules out 80%. The decoding loop, many small steps, is the risk. A short trial has to settle it.

### Not done

- No labbook job wrapper for `grpo.py` and `score.py` (job.py calls train.py only).
- The learning rate for 30M isn't chosen: 1e-5 ran for 6 steps without trouble, no more than that.

## The generator, the RL zone and our own test set (w-learn-ai-bceb77-gen, 2026-12-17)

Code in `math-world/rl_env/`. Make its environment once per machine with `rl_env/setup.sh` (needs uv). Works on the laptop and on Minerva (Linux), where the zone's problems match the laptop's at all 33 levels (`rl/zone_digest.py`, run by w-learn-ai-bceb77-rl).

| file | what it does |
|---|---|
| `zone.py` | what the trainer imports: `generate(kind, level, n, seed)`, `levels(kind)`, `LEVELS`, `TRAIN_KINDS`, `HELD_OUT_KINDS`. Plain Python; it talks to worker processes that run the generator |
| `gen_problems.py`, `worker.py` | the settings of every level, and the process that draws problems |
| `build_tests.py` | draws and freezes the test set, and writes `blocked.bin` |
| `recompute.py` | works out an answer again from the question's text alone |
| `check_generator.py`, `check_scan.py`, `check_zone.py` | the checks below |

### The generator runs

DeepMind's code at commit 7f13bf6 (June 2019), unchanged, with Python 3.8.20, numpy 1.17.3 and sympy 1.4. Python 3.7 is no longer offered by uv, and 3.8 is from October 2019. All its kinds generate; none fails.

- **Answers.** Recomputed from the text for the ten kinds used here and their ten extrapolation forms. DeepMind's released files: 5,000 questions a file (300 for roots), 0 wrong. Freshly generated: 0 wrong, 30 to 2,000 a kind.
- **Form.** Same opening words as the released files, and mean lengths within sampling noise.
- **Probability** was 4 to 170 questions a second, because DeepMind's code lists every outcome. We use the exact formula instead. It agrees with DeepMind's own code on 800 of 800 questions, and our questions match the released ones in length and in the share answered 0 or 1.
- **Sorting whole numbers** uses a faster test for repeats, with the same rule. Over 40,000 lists each way, 0.86% (theirs) and 0.96% (ours) held a fraction or decimal, within chance.
- **Repeatable.** sympy draws from Python's shared random stream, by an amount that depends on its cache, so the same seed first gave different problems. The generator now has a stream of its own. The same seed gives the same problems with 1, 3 or 5 processes, whatever ran before.

### DeepMind's size settings

"Size" is the generator's entropy: roughly, how many random digits are spread over the question. Every question is at most 160 characters and every answer at most 30.

| kind | train-easy | train-medium | train-hard | extrapolation |
|---|---|---|---|---|
| add_sub_multiple, mul_div_multiple: ops | 3 to 4 | 3 to 5 | 3 to 6 | 9 to 11 |
| the same: size | 3 to 5.3 | 5.3 to 7.7 | 7.7 to 10 | 10 to 12 |
| sort: how many numbers | 3 to 5 | 3 to 6 | 3 to 7 | 9 or 10 |
| sort: size | 3 to 5.3 | 5.3 to 7.7 | 7.7 to 10 | 12 |
| both probability kinds: letters picked | 2 to 4 | 2 to 4 | 2 to 4 | 5 |
| the same: largest bag | 20 | 20 | 20 | 20 |

One op is one sign, so n ops means n + 1 numbers. The counts were also read off the released files. There, 99.9% of sort_more lists have 9 numbers, because 10 rarely fit in 30 characters. Probability has no difficulty setting at all: its three training files are drawn the same way.

### The RL zone

RL kinds: add_sub_multiple, mul_div_multiple (added here, as the other long chain), sort, and both probability kinds.

| level | arithmetic, two kinds: ops, size | sort: numbers, size | probability, two kinds: letters picked, largest bag |
|---|---|---|---|
| 1 | 3, 3 to 5.3 | 3, 3 to 5.3 | 2, 10 |
| 2 | 4, 3 to 5.3 | 4, 3 to 5.3 | 2, 20 |
| 3 | 4, 5.3 to 7.7 | 5, 5.3 to 7.7 | 3, 20 |
| 4 | 5, 5.3 to 7.7 | 6, 7.7 to 10 | 4, 12 |
| 5 | 5, 7.7 to 10 | 7, 8 to 10 | 4, 20 |
| 6 | 6, 7.7 to 10 | **8**, 8 to 10 | |
| 7 | **7**, 8 to 10 | **8**, 10 to 11.9 | |
| 8 | **8**, 8 to 10 | | |

Bold: longer than anything in the training text, and shorter than extrapolation. Probability has no such room, since training stops at 4 letters and extrapolation is 5.

- **Open, for Anurag:** the 30M model is already right 87 to 100% of the time on every sort and probability level (the trainer's section above), and no larger size is left below extrapolation. Within the limits only the mix can get harder, for example sorting only fractions and decimals.
- `generate()` never returns a question whose exact text is in our test set or in DeepMind's interpolate or extrapolate files for the RL kinds (139,965 questions, `blocked.bin`). Tested with 40 planted questions: all 40 dropped. A reworded or reordered copy would not be caught.
- The probability levels use only the letter bags DeepMind puts in training text, never the ones it keeps for its interpolate set.
- Speed on a quiet laptop, 4 processes: arithmetic 4,000 to 17,000 a second, sort 18,000 down to 2,000 at level 7, probability above 50,000.

### Kinds RL must never see

comparison__kth_biggest and arithmetic__mixed (close to the RL kinds), comparison__closest, and from other areas numbers__round_number and algebra__polynomial_roots. Their composed, more, longer and big forms are held out too. `generate()` refuses every kind outside the five RL kinds.

### The test set (dat-6d147b)

`math-world/data/new_tests/`, 30,000 questions, not in git. `build_tests.py make` then `freeze` rebuilds it; two separate builds were byte for byte the same. The script fixes Python's string hash seed itself (PYTHONHASHSEED=0). Before that was added, a rebuild without it changed the polynomial-root questions, which is why Minerva's first rebuild differed in both held-out parts; with the fix, the rebuild there matches the laptop's files (all.jsonl 646c4e48, `blocked.bin` the same; reported by w-learn-ai-bceb77-rl).

| part | kinds | questions | settings | sha256 |
|---|---|---|---|---|
| further_out | the five RL kinds | 5 x 2,000 | arithmetic 12 to 16 ops, size 12 to 16; sort 11 to 13 numbers, size 16 to 20; probability 6 to 8 letters, bags to 20 | 2b3609c0 |
| held_out_in_range | the five held-out kinds | 5 x 2,000 | DeepMind's interpolate settings | f4c95a48 |
| held_out_extrapolate | their extrapolation forms | 5 x 2,000 | DeepMind's extrapolate settings | ed7c5f55 |
| all.jsonl | all of the above | 30,000 | | 646c4e48 |

- **Answers:** 33,000 questions were drawn and recomputed from their text, 0 wrong. The first 2,000 of each 2,200 were kept.
- **Overlap, exact text:** 0 of the 33,000 in DeepMind's training files (all 56 kinds, all three difficulties), 0 in its interpolate and extrapolate files. The scan found all 478 known questions planted to test it. 0 among 354,000 zone problems drawn with blocking off.
- **Pieces:** nothing falls outside the menu. "Six", "Seven" and "Eight" at the start of a probability question have no piece of their own and are spelled by letters (2,025 questions), as "Five" already is in DeepMind's extrapolation files.
- **Sorting further out also means longer answers.** 11 numbers cannot fit in DeepMind's 30 characters, so this part allows 90; the longest answer is 76 pieces. A model that fails here may be failing at long answers, not only at sorting.

## First Minerva trial of RL on the 30M model (w-learn-ai-bceb77-rl and its Minerva partner, 2026-12-17)

job-9b0101, LSF 287636362, code cc6933c, 1 H100 on gpuexpress, folder `approaches/apr-bb5d62/mdl-857d0c/jobs/2026-12-17_0106-mdl_857d0c`. 1,025 problems a step, 16 attempts, learning rate 1e-5, all five kinds. **It crashed at step 306, after 13.7 of its 19 minutes, out of GPU memory, and the GPU was under 80% busy.** Weights of step 200 are on scratch; the attempts of the last step weren't saved.

- **GPU busy:** 48.5% over the whole job and 52.4% over its last 10 minutes (nvidia-smi every 2 s); 57.9% by the queue's own count (every 30 s, 28 samples).
- **Seconds a step, last third:** 2.40, of which sampling 1.87 and the update 0.53. Waiting for problems: 0.
- **Memory:** at the crash 51.9 GB was in use and 24.3 GB lost in gaps between pieces. The old sampler took and freed tens of GB each step, in pieces of changing sizes. That explains the crash. It is also the likely cause of the idle GPU, not shown yet.

Averages over stretches of 34 steps, share of attempts right (share of groups skipped):

| steps | add_sub, level 7 | mul_div, level 8 | sort, level 7 | level set, level 5 | sequence, level 5 | KL to start | slope |
|---|---|---|---|---|---|---|---|
| 35-68 | 0.498 (41%) | 0.787 (73%) | 0.984 (94%) | 0.978 (92%) | 0.982 (92%) | 0.19 | 6.1 |
| 103-136 | 0.565 (47%) | 0.837 (79%) | 0.991 (97%) | 0.986 (94%) | 0.985 (94%) | 0.25 | 7.6 |
| 171-204 | 0.593 (49%) | 0.843 (82%) | 0.992 (97%) | 0.987 (95%) | 0.991 (96%) | 0.29 | 8.6 |
| 239-272 | 0.617 (51%) | 0.856 (84%) | 0.993 (97%) | 0.991 (96%) | 0.991 (96%) | 0.33 | 9.7 |
| 273-306 | 0.635 (52%) | 0.860 (84%) | 0.993 (97%) | 0.990 (96%) | 0.992 (96%) | 0.32 | 9.9 |

Every kind reached these levels by step 27; only add_sub stopped short of its top (8). By the end 154 of 1,025 groups a step were kept. These are rates on training problems; nothing has been scored, so they don't say whether this is sharpening or new skill.

**Changed since:** the sampler keeps one fixed block for the cache, taken once (same answers as before, token for token, on the laptop), and the log records sampling's parts and the memory calls. With 24 to 30 GB for the block, the rest is free for the update. Not yet run on an H100.

**Learning rate, 1e-5:** in a short 30M comparison on the laptop, 3e-5 was at KL 0.111 by step 5 against 0.018 for 1e-5. In the trial the clip was never reached, so 1e-5 is on the careful side.

**On Minerva:** the generator gives the laptop's problems (fingerprint 9b2f50c2, `rl/zone_digest.py`). dat-6d147b, dat-3e81c4, dat-a96d02 and dat-71fb5e were rebuilt there and match the laptop's sha256. Experiment 4 has its own worktree, `Learn-AI-rl`, and queue project, `learn-ai-rl`. Two leftovers on scratch wait for Anurag's word to delete: `learn-ai/dat-6d147b-unseeded-minerva` (a first rebuild that didn't match) and `datasets/outside-build/` (the outside sets' downloads).

### Decided by Anurag after the first trial (2026-12-17, via learn-ai-63)

- **A second 20-minute trial** on one H100, same settings with the sampler's cache fixed at 30 GB. It passes only at 80% busy or more, past step 306, with no memory error.
- **The full run's problem mix:** 10% of problems for sort and 10% for each probability kind, as proposed to him after the trial; the two arithmetic kinds divide the rest, 35% each. Why: those three kinds were 98 to 99% right and took three fifths of the problems. In the code: `--shares` (`SHARES` in rl_job.py), `comparison__sort:0.1+probability__swr_p_level_set:0.1+probability__swr_p_sequence:0.1`. The second trial keeps the even mix.
- The full run waits for the second trial's numbers and his yes.

## Second Minerva trial: out of memory at step 7 (2026-12-17)

job-ab9ddb, LSF 287638162, code 1ec96e7, folder `.../jobs/2026-12-17_0143-mdl_857d0c`. It ran for under a minute, so there is no busy share and no learning to read. It didn't pass.

- **Cause, an error in the sampler's fix (w-learn-ai-bceb77-rl):** the cache was meant to take 30 GB and took 60. The rotary step hands keys over in float32 even when the model runs in bfloat16, and the block was made in the keys' format. Checked on the laptop: keys float32, values bfloat16.
- **Also found:** a training pass holds about 0.25 MB a place for the 30M model (measured on the laptop's CPU, so approximate). 2,048 attempts of up to 128 places come to about 66 GB. Trial 1 had room for such a pass only when the sampler's memory happened to be free.
- **The idle GPU is not explained.** The first trial's notes blamed memory calls. In trial 2 those calls stopped (109 in all, no retries) and sampling took just as long: 1.4 to 2.0 s at steps 2 to 6, against 1.2 to 2.0 s in trial 1. The program's own cost of a decoding pass, 2.6 ms on the laptop, is too small to explain it either.

Changed since, tested on the laptop, not yet run on an H100:

- The cache is kept in bfloat16, at the size asked for, and a test checks that size.
- A training pass is limited by places (`--micro-places`, 65,536, about 17 GB), not by attempts.
- Questions with answers of like length are sampled together. Worked out for 4,096 problems in the full run's mix: 47 decoding passes instead of 85, with 8,300 attempts in each instead of 4,600.
- `--profile-step` times every operation of one step, on the CPU and the GPU (`profile-sampling.txt`, `profile-update.txt`).

### Decided by Anurag after the second trial (2026-12-17, via learn-ai-63)

- **A third 20-minute trial** on one H100, set up as the full run would be: his problem mix, 4,096 problems a step, the memory fixes, and one step timed operation by operation. It passes at 80% busy or more, with no memory error, over the full 19 minutes.
- **The mix, confirmed:** 10% each for sort, probability level set and probability sequence; 35% each for add_sub_multiple and mul_div_multiple.
- The full run still waits for his yes.

On Minerva each job is bound to its own cores (checked by w-learn-ai-bceb77-rl-minerva on a running job), so other jobs can't take time on ours.

## Third Minerva trial: stopped by the generator at step 28 (2026-12-17)

job-6476d8, LSF 287638991, code ba15b07, 3.0 minutes, his mix, 4,096 problems a step. It didn't pass.

- **Cause:** a rare assertion inside DeepMind's arithmetic code (`sample/arithmetic.py` line 197) makes the whole request fail. The laptop reproduces it: `generate("arithmetic__add_sub_multiple", 7, 1434, 1369159018)`. Over 31 steps' worth of problems (127,038) on the laptop, 3 requests failed.
- **Fixed in the trainer:** a failed request is asked again with the next seed, and counted in the log (`generator_failed`). `rl_env/worker.py` is unchanged.
- **Memory is right now:** 63.3 GB at most, no retries, no warnings.
- **GPU busy:** 51.8% over the 3 minutes, start-up included; the queue says 47%. Still far under 80%.
- **Seconds a step, last third:** 6.12 = sampling 2.73 + update 3.20. So 1.70 hours per 1,000 steps, each four times the first trial's step. About 1,167 of 4,098 groups were kept.
- **Reward at step 27:** add_sub 0.572 (level 7), mul_div 0.835 (level 8), sort 0.991 (level 7), level set 0.981 and sequence 0.985 (level 5). KL 0.28 at step 25. Too short to say more.

**The idle GPU is still not explained.** Ruled out so far: memory calls (trial 2), other jobs on our cores, torch's threads (torch already kept to the job's 8), and making the next batch in the background (on the laptop it takes 0.05 s of the program's own time and adds 0.1 to 0.2 ms to a decoding pass, against about 33 ms a pass on the H100).

`rl/bench.py` (BENCH=1 in rl_job.py) is made to find it: one batch, the GPU's busy share for sampling and for the update apart, three ways of computing attention while decoding, and every operation timed. A few minutes, no training. Tried on the laptop, where there is no busy share to read.

## Diagnosis job: where a step's time goes (2026-12-17)

job-49d0a8, LSF 287639474, code 0d52863, 2.0 minutes, no training, 4,096 problems in the full run's mix.

| part, on its own | seconds | GPU busy |
|---|---|---|
| sampling, as now | 1.65 | 95.2% |
| sampling, attention by plain arithmetic | 4.53 | 94.7% |
| sampling, keys and values copied together first | 2.73 | 76.9% |
| update, 35,792 attempts | 5.62 | 89.8% |

So both halves keep the GPU busy alone. In trial 3 the same sampling (70 passes) took 2.73 s: about a second a step is lost in sampling, only during training. Suspected, not shown: the next problems are made at that moment, in a thread of the trainer. Problems are now made in a process of their own (`Apart` in `problems.py`), and `feed_test.py` measures the effect without a GPU. On the laptop the thread costs only about 0.05 s.

**Rule (Anurag, via learn-ai-63): no compute on Minerva's login nodes.** They are for files, git and submitting jobs. Test-set builds, fingerprints and checks go in batch jobs. Some of ours ran there earlier today, before this was passed on.

## Fourth Minerva trial: runs to the end, 71% busy (2026-12-17)

job-534f67, LSF 287639833, code 4b04aac, 19.2 minutes, 221 steps, his mix, 4,096 problems a step, problems made in their own process. **It missed the pass mark on busy share only.**

- **GPU busy:** 71.3% whole job, 73.4% last 10 minutes (every 2 s); 68% by the queue.
- **Memory:** 49 GB at most, no warnings. One generator failure, asked again.
- **Seconds a step, last third:** 4.56 = sampling 2.25 + update 2.32 + waiting 0.01. 1.31 hours per 1,000 steps. Waiting, sampling and updating fill 1,140 of the job's 1,154 seconds, so nothing is lost between them.

Share of training attempts right (level):

| steps | add_sub | mul_div | sort | level set | sequence | kept of 4,098 | KL to start |
|---|---|---|---|---|---|---|---|
| 21-40 | 0.586 (7) | 0.834 (8) | 0.989 (7) | 0.983 (5) | 0.984 (5) | 1,076 | 0.30 |
| 81-100 | 0.593 (8) | 0.878 (8) | 0.993 (7) | 0.989 (5) | 0.992 (5) | 904 | 0.47 |
| 141-160 | 0.643 (8) | 0.891 (8) | 0.992 (7) | 0.991 (5) | 0.992 (5) | 827 | 0.58 |
| 201-220 | 0.695 (8) | 0.898 (8) | 0.995 (7) | 0.990 (5) | 0.994 (5) | 734 | 0.59 |

Every kind is now at its top level, and add_sub is about to leave the 30 to 70% band there. Training rewards only: nothing has been scored. Weights at step 221: `ckpt.pt` in scratch `learn-ai/runs/2026-12-17_0226-mdl_857d0c`.

**Why sampling is still slow, the present suspect:** with about 70 passes it took 2.34 s here and 1.65 s in the diagnosis, which repeated the same problems. In training nearly every pass has a batch size and length not met before: counted on the laptop with 1,024 problems, 43 to 72 new sizes a step. cuDNN, the H100's attention, seems to be set up anew for each. The diagnosis hints at it: the first turn of one sampling test took 2.2 s longer than its repeats, and the update's first turn 1.6 s longer. Not shown directly yet.

**Changed since:** batches keep to a few sizes (`GRID` in `sample.py`), so new sizes fall to none after a few steps, with the same greedy answers. `model.py` lets the cache be read a little past what is written, hidden by the mask. `bench.py` now compares the two with new problems each turn, with and without cuDNN. Tested on the laptop, not yet on an H100.

### Decided by Anurag after the fourth trial (2026-12-17, via learn-ai-63)

- **A second diagnosis job** (one H100, under 10 minutes), with new problems each turn, with and without the change to batch sizes.
- **Then the full run, 400 steps, with his mix,** only if sampling (with the change) and the update are both above 85% busy. The busy share is checked at 10 minutes, and the run is stopped if it is under 80%. If the diagnosis is under 85%, the run doesn't start.
- Scoring trial 4's weights is not approved yet.

### Approved by Anurag (2026-12-17, via learn-ai-63): scoring trial 4's weights

One job on one H100, about 20 minutes at most, KIND=trial, never a result cell: the weights of step 221 against the 30M start. Questions per kind: 5,000 in range and 5,000 from DeepMind's extrapolation set for the RL kinds, all 2,000 further out, and 1,000 for each held-out kind (in range and extrapolation), so about 70,000 questions with 64 attempts each, for both models.

For this, `score.py` can narrow a set (`interpolate@rl:5000`), and it counts new answers both ways: `new` is right on the RL model's first try where the start never was in 64 tries or greedily; `gone` is the reverse, which shows how much of `new` could be luck. Sampled attempts stop at the longest right answer of their batch. An attempt still writing then can't match exactly, so no verdict changes (tested). First tries still run to 100 pieces.

## Second diagnosis: new batch shapes were the cause (2026-12-17)

job-c68caf, LSF 287640529, code 0d2a4c5, 2.8 minutes, no training, 4,096 new problems each turn in the full run's mix.

| part | seconds a turn | GPU busy |
|---|---|---|
| sampling, batches kept to a few sizes (used now) | 1.51 to 1.88 | 87.6% |
| sampling, any size, as in the trials | 2.51 to 4.28 | 45.9% |
| sampling, any size, cuDNN off | 1.59 to 1.78 | 93.8% |
| sampling, few sizes, cuDNN off | 1.61 to 1.71 | 95.0% |
| the same problems again, few sizes | 1.52 to 1.53 | 96.0% |
| update, 35,808 attempts | 5.57 to 6.41 | 93.4% |

cuDNN, the H100's default attention, is set up anew for each batch shape. Both parts are above Anurag's 85%, so the full run goes ahead at fa54715: 400 steps, checked at 10 minutes. For later runs, cuDNN off in sampling looks a little better; its effect on the update hasn't been measured.

### Scoring trial 4's weights, first attempt: out of memory (2026-12-17)

LSF 287640732, code fa54715, 1.6 minutes. It finished one part, the start on the 25,000 in-range questions (72.6 s), then ran out of GPU memory on the next part's first tries. An error in the scorer's batching (w-learn-ai-bceb77-rl): with one attempt per question, up to 20,480 prompts were read at once beside the 40 GB cache. Now a batch reads at most 131,072 places of prompts; for the job's real questions that comes to about 13.5 GB, worked out by hand, beside a 30 GB cache. A second attempt waits for Anurag's yes.

**The full run uses 0d2a4c5,** the code the second diagnosis ran, not the later scorer commits. Its trainer code is the same as trial 4's; only the shape change is new, and the diagnosis ran that on an H100.

## The full run: RL on the 30M model, 400 steps (2026-12-17)

job-31bf57, req-37e6e9, LSF 287640980, code 0d2a4c5, 25.2 minutes, folder `approaches/apr-bb5d62/mdl-857d0c/jobs/2026-12-17_0304-mdl_857d0c`. Anurag's mix, 4,096 problems a step, 16 attempts, learning rate 1e-5.

- **GPU busy:** 86.6% at the 10-minute check, 88.8% over the whole job, 90.8% in the last 10 minutes; 92% by the queue.
- **Memory:** 52 GB at most, no warnings. One generator failure, asked again.
- **Seconds a step, last third:** 3.29 = sampling 1.53 + update 1.76. 0.92 hours per 1,000 steps.
- **Weights:** `final.pt` in scratch `learn-ai/runs/2026-12-17_0304-mdl_857d0c`, sha256 b0dc5bef...73ea839c, with `ckpt.pt` beside it. Not yet copied to work or the laptop.

Share of training attempts right. The first column is the start on its own at the same level, from the early check (120 problems a level, before the generator was finished, so rough):

| kind (top level) | the start, same level | steps 101-150 | steps 251-300 | last 4 steps | groups drawn | all right | all wrong |
|---|---|---|---|---|---|---|---|
| add_sub_multiple (8) | 0.19 | 0.614 | 0.743 | 0.800 | 573,600 | 270,467 | 75,695 |
| mul_div_multiple (8) | 0.62 | 0.887 | 0.905 | 0.905 | 573,600 | 474,904 | 34,200 |
| sort (7) | 0.91 | | | 0.995 | 164,000 | 159,614 | 213 |
| probability, level set (5) | 0.94 | | | 0.996 | 164,000 | 157,938 | 358 |
| probability, sequence (5) | 0.94 | | | 0.995 | 164,000 | 157,949 | 300 |

- Every kind reached its top level: the probability kinds by step 9, sort by 13, mul_div by 15, add_sub by 91.
- For the `reachable` grid: every kind starts at level 1, so its start rate (first 4 steps, 0.993 to 0.999) is on far easier problems than its end rate. The two can't be read as a change.
- add_sub at level 8: groups with no right attempt fell from 17.7% (steps 101-150) to 9.3% (351-400), still falling slowly. mul_div has levelled off at about 0.91, with 5% of its groups all wrong.
- KL to the start rose to 0.64 and is levelling off. The spread of shares (entropy) fell from 0.170 to 0.149.
- The slope grew from about 4 to 13, with a peak of 40, and is cut to 1 each step. No harm seen; worth watching in a longer run.

These are rewards on training problems. Whether the model gained new skill, or only became steadier, needs the scoring against the start.

### Approved by Anurag (2026-12-17, via learn-ai-63): scoring the full run, as the result

The full run's final weights (job-31bf57) against the 30M start, in one job, KIND=full. It counts as the result, with the sample size noted. Trial 4's weights are not scored.

| set | questions per kind | tries | for |
|---|---|---|---|
| DeepMind interpolation, RL kinds | 5,000 of 10,000 | first + 64 | past the edge, sharpening |
| DeepMind extrapolation, RL kinds | 5,000 of 10,000 | first + 64 | past the edge, sharpening |
| dat-6d147b further out, RL kinds | all 2,000 | first + 64 | past the edge, sharpening |
| DeepMind interpolation, held-out kinds and their composed forms (9) | 5,000 | first | other kinds |
| DeepMind extrapolation, held-out kinds (5) | 5,000 | first | other kinds |
| dat-6d147b, held-out kinds' extrapolation forms (5) | all 2,000 | first | other kinds |
| MATH easy, SVAMP, SVAMP bare | all | first | outside wording |

`score.py` writes each question's first answer and its count of right samples to scratch (`counts-*.jsonl`), and 10 examples a set into the job's folder. The cells are filled from that job afterwards.

## Result: the full RL run against the 30M start (2026-12-17)

Scoring job-31357b, LSF 287642326, code ac4dba5, 9.1 minutes, 92.6% busy, 50 GB, no warnings. 5,000 questions per kind from DeepMind's two sets (10,000 exist), every question of the others; 64 samples at temperature 1. 48 cells filled by `fill_cells.py`. One RL run, one seed. Per question counts: `counts-start.jsonl` and `counts-rl.jsonl`, on work in `learn-ai-weights/maths-30m-rl/`.

**Sharpening or new** (the RL kinds together, % of questions):

| | start, best of 1 | 4 | 16 | 64 | RL, first try | RL, best of 64 | start never right in 64 | of those, right on RL's first try | the reverse |
|---|---|---|---|---|---|---|---|---|---|
| in range (25,000) | 88.3 | 92.5 | 94.7 | 96.0 | 92.8 | 95.7 | 1,005 | 121 | 81 |
| DeepMind extrapolation (25,000) | 11.0 | 18.6 | 28.2 | 37.9 | 38.3 | 48.4 | 15,535 | 3,670 | 187 |
| further out (10,000) | 2.4 | 4.1 | 7.2 | 11.3 | 3.8 | 8.2 | 8,869 | 55 | 45 |

"The reverse" is right on the start's first try and never right for RL in 64 or on its first try. "Never" counts the first try too.

**The extrapolation column by kind.** One kind makes most of it:

| kind | start first try | start best of 64 | RL first try | RL best of 64 | start never | of those, RL first try | the reverse |
|---|---|---|---|---|---|---|---|
| sort_more | 13.6 | 34.5 | 94.4 | 98.5 | 3,275 | 3,003 | 0 |
| add_sub_multiple_longer | 7.7 | 66.1 | 27.9 | 57.9 | 1,695 | 313 | 107 |
| mul_div_multiple_longer | 28.3 | 67.8 | 56.6 | 69.0 | 1,610 | 335 | 42 |
| swr_p_level_set_more_samples | 5.1 | 11.2 | 5.5 | 8.3 | 4,440 | 13 | 17 |
| swr_p_sequence_more_samples | 7.4 | 9.7 | 7.0 | 8.3 | 4,515 | 6 | 21 |

- **Sorting: new reach.** DeepMind's extrapolation asks for 9 numbers (9 of 10,000 questions ask for 10). The start's text went to 7, RL practised up to 8. RL's first try is far above the start's best of 64. It stops there: with 11 to 13 numbers both are at 0, in 64 tries.
- **Long arithmetic: mostly steadier.** First tries rise a lot (7.7 to 27.9, 28.3 to 56.6) but stay under the start's best of 64. add_sub's own best of 64 fell. `new` is above the reverse in both, so there may be a little new as well.
- **Probability: no change past the edge.** RL's top level there is still inside the training text. In range its first tries rose from 82.4 to 86.5.
- **Other kinds: no carry-over.** First tries on held-out kinds: 84.0 to 83.5 in range, 50.4 to 50.5 on DeepMind's extrapolation, 51.2 to 51.0 on ours. In range 1,000 questions were gained and 1,222 lost, a small but real loss. kth_biggest_more, the kind nearest to sorting longer lists, went from 25.7 to 23.8.
- **Outside wording: no change.** MATH easy 6.1 to 6.2, SVAMP 0.4 to 0.2, SVAMP bare 95.9 to 96.4.
- **Beside ten times the size** (experiment 3's 300M model, all 10,000 questions, no RL): sort_more 59.4 against 94.4 here; add_sub_multiple_longer 66.0 against 27.9.

Not settled: whether sorting's gain comes from the reward or only from seeing lists of 8 numbers. A model trained the ordinary way on the same RL problems would tell them apart.

## The control: ordinary training on the RL run's problems (approved by Anurag 2026-12-17, via learn-ai-63)

Question: did the reward make the gains, sorting's above all, or only the practice? mdl-8f543f, apr-65e173.

- **Problems:** the RL run's own 1,639,200, made again from its config and log (`rl/control_data.py`): same seeds, mix, exclusions and levels at every step. Checked on the laptop: the first and last batches match the examples the run saved. Each is read once, in the run's order, shuffled within a step.
- **Training** (`rl/control.py`): next-piece prediction on the whole question and its answer, as experiment 3 trained, with its packing, 128 windows a step, optimiser settings and schedule (a short rise, then down to a tenth of the peak).
- **Learning rate:** experiment 3's 30M run peaked at 1e-3 and ended at 1e-4. Which peak suits a short continuation isn't known, so the trial tries 3e-5, 1e-4, 3e-4 and 1e-3, all on the whole data. Rule, set before any was run: the highest mean share right, first try, on 1,000 fresh problems per kind at the top levels. No test set is used to choose.
- **What differs from RL besides the reward:** the control is shown the right answer to every problem, and sees each once; RL saw only right or wrong, for 16 tries, and learnt only from groups with both (4.9 million attempts). So the two are matched on problems, not on computing: about 90 million pieces here, some two minutes on an H100.
- **Scoring:** the same questions, seeds and tries as the RL run. The start's and RL's answers are read from job-31357b's files; only the control is run.
- **Jobs** (`control_job.py`): data (CPU only); trial (the four rates); full (the chosen rate trained again, then scored in the same job, so the GPU stays busy).

### The control's jobs (2026-12-17)

| job | what | time | GPU busy |
|---|---|---|---|
| req-b06c7b, LSF 287644326 | the problems made again, dat-9e9d36: 400 steps, 1,639,200 questions | 4.5 min | 0% |
| req-150243, LSF 287645342 | trial of four peak rates | 6.7 min | 79.1% |
| req-837498, LSF 287646154, code 936a99f | peak rate 3e-4: training 2.5 min, then scoring | 7.6 min | 80.7% |

- The first job needed no GPU and was asked for without one, but labbook adds a GPU to every job of this project, so it held an H100 unused.
- The trial was just under the 80% rule. Anurag approved the full run knowing that (via learn-ai-63).
- Mean share right on the fresh top-level problems, first try: start 75.8, RL 94.0, control 95.8 / 97.5 / 97.9 / 95.5 at 3e-5 / 1e-4 / 3e-4 / 1e-3. The full run at 3e-4: 97.9.
- Weights: `final.pt` sha256 5cb8aea4...ce68b6237, on work in `learn-ai-weights/maths-30m-control/` with `counts-control.jsonl`. The trial's four `final-<rate>.pt` are on scratch, `runs/2026-12-17_0454-mdl_8f543f/`.

## Result: the control beside the start and RL (2026-12-17)

Same questions and tries for all three. 21 cells filled by `fill_cells.py`. One run and one seed each.

**sort_more** (DeepMind's longer lists, 5,000 questions, %):

| | first try | best of 64 | right on the first try where the start never was (3,275) |
|---|---|---|---|
| start | 13.6 | 34.5 | |
| RL | 94.4 | 98.5 | 3,003 |
| control | 95.2 | 99.1 | 3,137 |

**Sharpening** (the five RL kinds together, % of questions, first try / best of 64):

| | in range (25,000) | DeepMind extrapolation (25,000) | further out (10,000) |
|---|---|---|---|
| start | 89.9 / 96.0 | 12.4 / 37.9 | 2.8 / 11.3 |
| RL | 92.8 / 95.7 | 38.3 / 48.4 | 3.8 / 8.2 |
| control | 49.3 / 61.2 | 38.9 / 50.9 | 2.9 / 6.7 |

First try here is the greedy answer. The grid's best_of_1 is one sampled answer (control: 48.1, 37.7, 2.7).

**DeepMind extrapolation by kind, first try:** add_sub_multiple_longer 7.7 / 27.9 / 34.5 (start / RL / control), mul_div_multiple_longer 28.3 / 56.6 / 50.2, level set 5.1 / 5.5 / 7.4, sequence 7.4 / 7.0 / 7.3.

**Other kinds, first try** (start / RL / control): in range 84.0 / 83.5 / 5.3, DeepMind's extrapolation 50.4 / 50.5 / 1.3, ours 51.2 / 51.0 / 1.3. SVAMP bare, all questions: 95.9 / 96.4 / 59.0.

- **Sorting's gain does not need the reward.** Ordinary training on the same problems reaches the same place on 9 numbers (RL right and control wrong on 212, the reverse on 250). This settles the question left open above: practice on lists of 8 is enough.
- **The control lost nearly everything it did not practise at the end.** It is not a scoring fault: the replies show it. Asked which number is closest, it writes a sorted list.
- **It lost smaller sizes of its own kinds too.** In-range sorting fell from 98.3 to 8.1. By list length, 3 to 7 numbers: 0, 0, 0, 5.5, 50.0. It repeats numbers to make the list longer. Probability: about 84 to 86 with four letters, 10 to 22 with two or three. The problems were read in the run's order, so after the first few steps nearly all were at the top sizes (sort stays at level 7 from step 13).
- **RL had the same problems in the same order and kept the rest.** This does not show that the reward itself protects it. RL also had a pull back to the start (KL 0.02), a peak rate 30 times lower (1e-5), and skipped groups already all right. The control had none of these.
- **A weakness of the design:** the rate was chosen on top-size problems only, which cannot see forgetting. A lower rate may forget less: 3e-5 also beat RL on those problems (95.8 against 94.0) and has not been scored on the test sets. So "ordinary training forgets" holds for this setup, not for ordinary training in general.

Not run, needs Anurag's word: scoring the trial's saved 3e-5 weights on the same sets.
