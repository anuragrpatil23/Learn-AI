# Experiment 6 notes: large models measured from outside

Session: w-learn-ai-8a45fc. Reports go to learn-ai-63. Brief: the vault's `experiment_06/briefs/2026-12-17-measure-the-body.md`. Reread this file after any compaction.

## Code (`body/`)

- `questions.py` writes `questions.json` (not in git, sha256 70d509dc5ff61140...; the seed remakes it).
- `ask.py` asks one body everything, greedily, in float32. Replies go to `out/<body>/`, one file per prompt, so a stopped run carries on.
- `table.py` writes `out/table.json`. `check_batching.py` compares batched replies with one at a time. `count_spellings.py` counts spellings in the training questions.
- Environment: `body/.venv` (torch 2.15.0, transformers 5.27.1). Run with `DYLD_LIBRARY_PATH` unset.

## How every body is asked

- **DeepMind:** 200 questions per kind, seed 0, from interpolate (56 kinds) and extrapolate (15 kinds).
- **The prompt for Qwen,** the same everywhere: three solved training questions of the same kind (one easy, one medium, one hard), then the question. Each question is one line and each answer the next line, as in DeepMind's files:

      q1\na1\nq2\na2\nq3\na3\nquestion\n

  An extrapolation kind uses the solved questions of its base kind, so the shots never show the bigger sizes. The exact text of every prompt is under "shots" in `questions.json`.
- **Our models get no solved questions,** because they were trained on one question at a time. So Qwen and our ladder differ in this as well as in everything else.
- **Right** means the reply up to the newline (Qwen) or `<end>` (ours) is the answer exactly. A reply with no end in 100 pieces is wrong.
- **Sums** are asked as "What is 4 + 3?". For Qwen, the three solved questions before a sum contain no sign at all ("What is 1212 divided by 202?"), so the prompt doesn't favour a spelling. The spacing family is also asked after three spaced sums and after three tight sums.
- **Spacing:** all 81 pairs of 1 to 9, and 200 pairs with a two-digit first number, the same pairs for every sign and spelling. The second number always has one digit.
- **"Drops the first number"** means a wrong reply equal to the second number, or to its negative for a minus.

## Checks

- 30M on this sample: 0.7585 / 0.4507. On the full tests: 0.7523 / 0.4459.
- Our models, padded batches against batches of equal length: 5,124 replies, 0 differ.
- Qwen 0.6B, batches with a shared cache against one at a time with `generate()`: 60 replies, 0 differ. Bigger batches against smaller: 1,124 replies, 0 differ.

## What the bodies do, all sizes but the 3B (2026-12-17)

Qwen is asked with three solved questions first, our models with none. "Sums" below are the single-digit ones, after the sign-free prompt for Qwen.

| | our 1M | 10M | 30M | 300M | Qwen 0.6B | 1.7B | 4B | 8B |
|---|---|---|---|---|---|---|---|---|
| DeepMind, interpolate (56 kinds) | 0.361 | 0.617 | 0.758 | 0.894 | 0.237 | 0.337 | 0.453 | 0.479 |
| DeepMind, extrapolate (15 kinds) | 0.235 | 0.391 | 0.451 | 0.594 | 0.223 | 0.292 | 0.386 | 0.402 |
| "4 + 3" | 63% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| "4+3" | 59% | 51% | 4% | 100% | 100% | 100% | 100% | 100% |
| "4+3", drops the first number | 1% | 16% | 94% | 0% | 0% | 0% | 0% | 0% |
| "4 - 3" | 89% | 100% | 100% | 100% | 100% | 100% | 94% | 100% |
| "4-3" | 1% | 5% | 0% | 95% | 100% | 100% | 100% | 100% |
| "4-3", drops the first number | 14% | 44% | 100% | 4% | 0% | 0% | 0% | 0% |
| "8 / 2", whole answers | 52% | 52% | 22% | 100% | 100% | 100% | 100% | 100% |
| "8/2", whole answers | 43% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| two-digit times two-digit (100 sums) | 11% | 40% | 73% | 99% | 66% | 88% | 98% | 93% |

The app's stimulus families (every digit in the same place, every sign, one digit against two): all Qwen sizes, our 10M and our 300M get all of them right. The 30M misses only "4+3". The 1M misses several.

### With size

- Both ladders improve on DeepMind at every step. Qwen's last step, 4B to 8B, is small: 0.026 on interpolate, and 0.016 on extrapolate, which is within the noise of 3,000 questions.
- Dropping the first number rises to 30M, then nearly goes at 300M. In Qwen it doesn't appear at any size on `+`, `-` or `*`, apart from one reply at 4B.
- Our 30M, trained only on this maths, beats Qwen 8B on 62 of the 71 kinds, ties on 2 and loses on 7. That compares a specialist with a generalist given three solved questions, not one size with another.
- The clearest exception is sorting longer lists than training had (sort_more): Qwen 23%, 46%, 82%, 86%; our 30M 14%, our 300M 62%.

### Where Qwen agrees with the 30M

- **Products go wrong in the same place.** When the 30M misses a two-digit product, the last digit is still right in 23 of 27. In Qwen: 28 of 34, 12 of 12, 1 of 2, 6 of 7. So the middle digits fail, not the end. They differ in the size of the miss: the 30M gets the first digit wrong about half the time, and Qwen rarely does (3 of 55 misses over the four sizes; 8B: "71 * 68" gives 4738 for 4828).
- **Partly, the same kinds are hard.** Ranking the 56 interpolate kinds by score, Qwen 8B's order matches the 30M's at 0.67 and our 1M's at 0.87 (1 is the same order). Between neighbouring Qwen sizes it is 0.96 to 0.98.

### Where it doesn't

- Spacing makes little difference to Qwen's small sums. The exceptions are small or go away after solved sums, where the slips are mostly form: 0.6B on two-digit `+` (82% to 98% by spelling), 4B on `-` (75% to 100%). 1.7B's "4 -3" is the one case that appears after solved sums (83%, tight ones). Each is under its own heading below.
- Qwen does whole-number division in both spellings at every size. The 30M gets 22% of "8 / 2" and all of "8/2".
- Qwen's division losses are mostly a decimal or a mixed number where DeepMind wants a fraction.

### Which toy findings this bears on

- **The 4+3 failure (experiment 5).** The 30M carries the first number on the separate space before the sign. Qwen's tokeniser has no such piece: that space is joined to the sign (" +"), in every spelling. So Qwen can't use the 30M's route, and it gets the sums right. This fits the failure coming from the toy's menu and its training text, not from sums in general. It is seen from the outside only, so it doesn't show how Qwen does carry the first number.
- **It also isn't a fixed habit of our own recipe,** since the 300M, with the same menu and text, nearly loses it. What the 300M does instead would need a look inside.
- **The spelling counts.** Our models' weak spellings are those that are rare or missing in training. Qwen's text isn't known here, so this can't be checked for Qwen.
- **Number assembly (layer 0 head 0).** Qwen also reads numbers one digit at a time, so a head like it is a fair thing to look for. Nothing measured here shows it has one.

### Limits

- Each of our sizes is one trained model. A second 30M with another seed would show whether the rise and fall is about size or about that one run.
- 81 or 200 sums per cell, 100 per product size, so small gaps such as 98% against 93% mean little.

### Still to do

- Our 3B: training should end about 01:30 EST on 2026-12-18. No Minerva job has been used so far, and none will be asked for before a plan goes to learn-ai-63.

## Our 1M, 10M and 30M (2026-12-17)

Our 1M here is `maths-1m-rerun`. Single-digit first number, share right:

| | 1M | 10M | 30M |
|---|---|---|---|
| 4 + 3 | 63% | 100% | 100% |
| 4+3 | 59% | 51% | 4% |
| 4+3, drops the first number | 1% | 16% | 94% |
| 4 - 3 | 89% | 100% | 100% |
| 4-3 | 1% | 5% | 0% |
| 4-3, drops the first number | 14% | 44% | 100% |
| 4 / 3 | 46% | 44% | 42% |
| 4/3 | 58% | 95% | 100% |

- Dropping the first number gets more common with size up to 30M.
- For division the spaced spelling is the one that fails, and the wrong reply is something else (30M: "2 / 1" gives 3, "4 / 2" gives 4).
- **How training writes these sums** (first 60,000 questions of each of the training files, single-digit first number, sums standing alone and not inside a longer one): `+` 35,440 spaced and 106 tight; `-` 78,658 spaced and 0 tight; `/` 0 spaced and 748,280 tight; `*` 391 spaced and 2,373 tight. The 30M's large failures are on the spelling that is rare or missing. This is a match in the counts, not a test of the cause. Being rare isn't enough alone: "4 +3" never occurs in the count either, and the 30M gets it 100% right.

## Qwen 0.6B (2026-12-17)

- DeepMind: 0.237 interpolate, 0.223 extrapolate (our 30M on the same questions: 0.758, 0.451). It beats the 30M on one kind of the 71, comparison__sort_more (0.23 against 0.14).
- It never drops the first number on tight `+`, `-` or `*`, under any of the three prompts.
- On 81 single-digit sums it gets every `+`, `-` and `*` right in all four spellings after the sign-free prompt.
- With a two-digit first number and the sign-free prompt, `+` scores 98% "a + b", 95.5% "a+b", 88.5% "a +b", 81.5% "a+ b". Most of that is form, not arithmetic: of the 73 wrong replies, 48 repeat the sum and then give the right answer ("14 + 6 = 20"), 13 give the first number alone ("24 + 7" gives 24), and 12 are something else. After solved sums, spaced or tight, all four spellings are 99.5% or more.
- **Division is marked wrong mostly for its form.** It writes 16/5 as 3.2 or 3 1/5. When the answer is whole it gets 100% in every spelling. `table.py` has rows for this ("whole answers only", "right value in any form"). On the DeepMind kinds, replies that are the same number in another form were looked for in every kind: 14% of arithmetic__div, 6% of div_big, 3% or less elsewhere. Algebra written in another order was not looked for.

## Qwen 1.7B (2026-12-17)

- DeepMind: 0.337 interpolate, 0.292 extrapolate (0.6B: 0.237, 0.223; our 30M: 0.758, 0.451). It beats the 30M on two kinds of the 71: comparison__sort_more (0.46 against 0.14), and the level-set probability kind on longer samples (0.07 against 0.05, too small a gap to mean anything).
- After the sign-free prompt, `+`, `-` and `*` are 99% or more in every spelling, one or two digits. It never drops the first number on them. Whole-number division is 100% everywhere.
- 2 by 2 digit products: 88%, against 66% for 0.6B and 73% for the 30M.
- "4 -3" falls to 83% (67 of 81) after solved sums written tight; every other case of `-` is 98.8% or more. All 14 wrong replies are on sums with a negative answer, and all are minus the two numbers added: "1 -3" gives -4.
- Division that doesn't come out whole is still mostly written as a decimal. Some never end ("0.333..."), so they reach the 100-piece stop and count as wrong.

## The home network (2026-12-17)

The 4B and 8B downloads stall the Minerva copy completely (0 KB/s, against 216 KB/s with them paused), so they run one after the other, the Minerva copy first.

## Our 300M (2026-12-17)

final.pt is at `data/runs/maths-300m`, sha256 442132249d04...f885e, the same as the work copy.

- On this sample: 0.894 interpolate, 0.5943 extrapolate. On the full tests: 0.8925, 0.5904.
- **Dropping the first number rises to 30M and is nearly gone at 300M.** Single-digit sums, at 1M, 10M, 30M, 300M:
  - "4+3" right: 59%, 51%, 4%, 100%. Reply is the second number alone: 1%, 16%, 94%, 0%.
  - "4-3" right: 1%, 5%, 0%, 95%. Reply is the second number or its negative: 14%, 44%, 100%, 4% (3 of 81).
- **Spaced division is the one spelling still weak.** "8 / 2" with a whole answer: 52%, 52%, 22%, 100%. With a two-digit first number and any answer, spaced: 12%, 24%, 43%, 58%; tight: 30%, 46%, 90%, 100%.
- 95 of the 300M's 104 wrong divisions divide by only a factor of the second number: "35 / 8" gives 35/4, "31 / 6" gives 31/2.
- Each size is one trained model, so this rise and fall has been seen once. Whether a second 30M would drop the first number as often isn't known.

## Qwen 4B (2026-12-17)

- DeepMind: 0.453 interpolate, 0.386 extrapolate. Each Qwen size is better than the one before. It beats our 30M on five kinds of the 71, most clearly comparison__sort_more (0.82 against 0.14).
- After solved sums, spaced or tight, `+`, `-` and `*` are 100% in every spelling. Whole-number division is 100% after any of the prompts. 2 by 2 digit products: 98%.
- **The sign-free prompt hurts 4B's subtraction.** Its third solved question has decimals ("the difference between 1.432319 and 5" is 3.567681), and 4B then answers small sums with decimals: "4 - 3" gives 0.9999999999999999, "5 -1" gives 4.99999. "4 -3" falls to 75%, "4 - 3" to 94%, "4-3" stays at 100%. After solved sums there are no such misses. So read 4B's subtraction from the spaced and tight prompts; the prompt itself stays as it is, the same for every body.

## Qwen 8B (2026-12-17)

- DeepMind: 0.479 interpolate, 0.402 extrapolate. Better than 4B on 38 of the 56 interpolate kinds, worse on 13. It beats our 30M on seven kinds of the 71, most by a little; sort_more is the large one.
- `+`, `-` and `*` are 97.5% or more in every spelling after the sign-free prompt, and 100% after solved sums. Only 8 replies are wrong. Three of them add instead of subtracting when the minus touches the second number ("3 -2" gives 5, "14 -1" gives 15, "41 -3" gives 44). Two leave the minus off the answer ("7- 8" gives 1). The other three are 10 out or worse ("86 *7" gives 592, "92 +7" gives 10).
- 4B's decimal answers to small subtractions don't appear here.
- 2 by 2 digit products: 93%, 7 wrong. 4B has 2 wrong, one of them only for writing "5,922".
- Whole-number division is 100% everywhere. Of its 762 wrong divisions after the sign-free prompt, 407 are the right value in another form, 336 are within 0.01 of it, and 19 are something else, some of those only spacing ("2 / 3").
