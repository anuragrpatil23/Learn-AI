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

### What a 30M run would cost (an estimate; nothing has run on an H100)

- Laptop, 1,024 problems of 16 attempts, about 310 groups kept: sampling 3.4 to 30 s (others were using the laptop), update 18 to 43 s.
- H100: about 0.4 to 0.7 hours per 1,000 steps. The update (0.7 to 1.3 s a step) is worked out from experiment 3's measured 0.95M pieces/s, allowing for half that without compiling. Sampling (0.6 to 1 s) is a guess.
- GPU busy share: not measured. Making problems overlaps with the GPU's work, and work between GPU calls is about 0.03 s a step on the laptop, so nothing seen so far rules out 80%. The decoding loop, many small steps, is the risk. A short trial has to settle it.

### Not done

- No labbook job wrapper for `grpo.py` and `score.py` (job.py calls train.py only).
- The learning rate for 30M isn't chosen: 1e-5 ran for 6 steps without trouble, no more than that.
