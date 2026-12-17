# The full tended run (job-1815f1), by the session that tended it

Written 2026-12-17, right after the run, from `live-log.md` and the snapshot scripts in this folder. I had not read the other experiments' results, and no test set was scored. "Probes" are the training loop's 250 questions for each of 56 kinds. Scores such as 47 of 60 are from my own judging questions, up to 60 a form.

An example: at step 30,000 the model answered 19 + 12 * 9 with 31, doing one step and stopping. I added practice with small sums. At step 60,000 such questions were right in 47 of 60, from 0.

## What I changed, and when

Every change was to practice: new pools of questions, answered by code, and how often each kind is read. There were no weight edits and no rollbacks.

| Step | Change |
|---|---|
| 34,060 to 64,730 | Small sums with brackets, letters standing for numbers, odd spacing; then longer chains and several letters |
| 94,370 to 123,410 | A number in the generator's own questions replaced by a small calculation, in 13 pools, then 8 deeper ones |
| 153,280 to 185,730 | Long sums and products, functions of a letter, lines in shuffled order, numbers in words, decimals |
| 191,270 to 193,480 | Pools over the agreed size limits stopped or trimmed |
| 216,610 | The same replacing in 17 kinds at once, kept to the end |
| 259,920 to 272,470 | One function inside another, several calculations in a list, sums of products |
| 306,240 to 334,740 | Plain small cases: fractions, powers, equations, sequences, units; then joins for the last kinds |
| 365,560 to 453,310 | Brackets multiplied out, squared, then three; roots, factoring, bases; two shrunk pools put back (369,360 was a note only) |

## What I measured

Probes right rose at every 30,000-step snapshot, from 58.1% at 30,000 to 82.9% at 450,000, and were 82.9% at the close (step 467,318).

**Followed without being practised** (each left out on purpose at the time):
- Questions with a sum in place of a number, on five kinds no such pool touched: 198 of 293 at step 90,000, 232 at 120,000, 256 at 180,000. The same questions with a plain number were 279, 282 and 288.
- Plus with numbers in words, after practice with minus, times and "and": 0 to 56 of 56 (then down to 32, see below).
- z - x where z = x*y: 9 to at least 58 of 60.
- x**2 - c: 0 to at least 49 of 50. k*(x + a) = c: 2 to at least 49. c - a/b: 23 to 45. A sequence ending in + x: 15 to 39. Hours to minutes: 0 to 27.

**Did not follow:**
- Let x = 12 + 7. What is 9*x? stayed 0 of 60 after its two halves were practised apart. Practised directly, it reached 58.
- g(f(a)) and f(a) + f(b): 0 and 1 of 60 at step 240,000, two snapshots after functions were practised one at a time. Practised directly, 52 and 29 at the next.
- A bracket squared: 0 of 50 while two brackets written out were 45 of 50. Three brackets were wrong after squares were learnt (2 tried), and four after three were (2 tried).
- Two 12-digit numbers: 1 of 60 at the end. Chains of eleven: 6 of 60.

**Lost when practice shrank or stopped:** joined sorting 93% to 52% in one snapshot; adding four letters 49 to 5 of 50; plus with words 56 to 32 of 56.

**Weakest kinds at the close, by probes:** simplify_power 30%, list_prime_factors 34%, base_conversion 39%, simplify_surd 53%.

## What I think it means

- The model takes a practised rule to new numbers, wordings and kinds of question, and more readily late in the run than early. It does not by itself apply a rule more times, or to longer numbers, than it has seen.
- Showing one idea across many kinds seems to have worked better than more questions of one kind: joins moved 195 to 198 under the second and 198 to 232 under the first. Time alone may explain part of that.
- What I called learnt was often only kept up by what it was reading at the time.
- I can't say how much of the 82.9% is due to tending. This run has no untended twin in it, and some kinds no pool touched rose too, such as naming a coefficient (56% at step 30,000, 87% at the close). My judging questions are not neutral either: I practised much of what they showed.

## What I got wrong

- **Size limits.** long_add and longer_add went past the agreed limit, and about 140,000 over-limit sums were read. The laptop half caught it. DeepMind's big-sum extrapolation questions are not clean evidence for this model.
- **A late instruction.** Instruction 10 was followed about 15,000 steps late because I didn't check that its last pool was ready.
- **Stopping too soon.** I stopped pools as learnt when they weren't, and the skills fell.
- **Predictions.** My first two, that separate skills would join by themselves, both failed. I also called the joins and words with plus more settled than they were.
- **A wrong claim.** At step 360,000 I wrote that the training text never has two brackets that both keep two terms. It does, in about 0.56% of expand questions. The laptop half caught it, and note 015 corrects it.

## What I would do differently

1. Ask widely from the first snapshot. I looked at plain fractions, simple equations and units only at step 300,000, and at plain brackets at 360,000, and found scores at or near zero.
2. Start with many kinds and shapes at once, and shrink pools but never stop them.
3. Check each pool against the size limits by code before it is read.
4. Leave a fixed set of forms out for the whole run, so that carrying over can be judged at the end. I used up most of mine by practising them.
5. Judge the closing snapshot too. My questions ran on the job's spare cores and stop at step 450,000.
6. Run an untended twin with the same seed and length, and one given the same pools from the start. Only those can say what watching and choosing added.
