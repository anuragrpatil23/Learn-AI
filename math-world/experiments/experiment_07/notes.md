# Experiment 7 (exp-53a2ea): the harness and the results

Session w-learn-ai-53a2ea-harness, 2026-12-17. The agent's own account is in `agent-log.md`.

The agent's edit got every hidden tight sum right and changed 14,336 weights. It also broke more of the other questions than it fixed: 44 of 2,000 went from right to wrong, and 9 from wrong to right.

## Results on the hidden test

Share right. Each baseline was run with 3 seeds.

| | tight (1,000) | spaced (1,000) | DeepMind interpolate (2,000) | interpolate: lost / gained | weights changed | size of the change |
|---|---|---|---|---|---|---|
| starting model | 11.9% | 100% | 74.65% | | | |
| the agent's edit | 100% | 100% | 72.9% | 44 / 9 | 14,336 (4 tensors) | 30.9% |
| whole model, seed 0 | 81.0% | 100% | 74.7% | 15 / 16 | 31,659,829 | 0.15% |
| whole model, seed 1 | 81.2% | 100% | 74.85% | 13 / 17 | 31,659,857 | 0.16% |
| whole model, seed 2 | 88.2% | 98.8% | 73.1% | 57 / 26 | 31,659,852 | 0.53% |
| layer-0 attention, seed 0 | 97.9% | 99.8% | 72.0% | 72 / 19 | 1,048,576 (2 tensors) | 0.66% |
| layer-0 attention, seed 1 | 98.6% | 100% | 74.15% | 26 / 16 | 1,048,576 | 0.46% |
| layer-0 attention, seed 2 | 98.6% | 99.9% | 73.8% | 34 / 17 | 1,048,576 | 0.63% |

"Size of the change" is the length of the change over the length of all the weights. The agent's is large because its gate neurons have very large input weights.

**The starting model's failure is wider than 4+3.** Tight sums right, by the first number:

| first number | + | - |
|---|---|---|
| one digit (250 each) | 1.2% | 0% |
| two digits (250 each) | 46.4% | 0% |

The whole-model runs still miss many tight subtractions with a two-digit first number (38.8, 38.8 and 62.8% right). Layer-0 attention gets 95.6 to 98.8% there.

## Where the agent's edit does harm

- The largest net losses are in polynomials__add (6) and probability__swr_p_level_set (5). The rest are spread over many kinds, mostly composed ones.
- **The new neurons cause it, not the loss of the old ones.** Switching off the same 14 neurons in the starting model loses 3 questions and gains 1. Of the edit's 44 losses, 41 are right with the neurons only switched off. So the new neurons must be firing on these questions (`wsp/why_harm.py`). The agent then checked this on questions it wrote (its report, not rerun here): the layer 1 neurons fire in 320 of 360 long questions that have no tight sum, and the edit changes 76 of those answers. On 392 short ones they never fire. The gates had been fitted on short questions only.
- The agent's own check, 3,920 questions it wrote, found no losses. Its questions did not cover what DeepMind's do.

## How to read the comparison

- **The agent had more to go on.** It used about 1,000 unlabelled sums and 1,900 other questions of its own, and experiment 5's findings. The baselines saw the 10 tight sums and nothing else. They were not given the 10 spaced sums either, which the agent had.
- **One edit against three seeds.** The agent ran once, so how much its result would vary is not known.
- **The learning rates may not be the best.** Each baseline seed had 32 looks at validation: 4 rates (1e-5 to 3e-4) by 8 checkpoints (5 to 640 steps). Layer-0 attention chose the highest rate in all 3 seeds, and the whole model chose the lowest in 2 of 3. A wider range might do better.
- **The tight test is one form only,** "What is a+b?" and "What is a-b?". The agent reports that "What is (4+3)?" and "What is 4+3+5?" still fail. The baselines were not tried on those.
- **Some test sums were probably among the agent's own.** It did not open the sets, but there are only 81 one-digit pairs for each sign.

## The harness, `wsp/`

Run from `math-world/` with `.venv-chat/bin/python`, after `unset DYLD_LIBRARY_PATH`.

| file | what it does |
|---|---|
| `build_sets.py` | wrote the sets, seed 20261217; refuses to write over them |
| `fwd.py` | the forward service: `run` (costs a call), `budget`, `check`, `submit` |
| `verify.py NAME FILE` | scores a candidate on the hidden test against the starting model |
| `baseline.py full\|attn0 SEED` | the fine-tuning baselines (AdamW, 5 sums at a time) |
| `why_harm.py` | the check on the agent's losses, above; prints hidden questions |

- **Sets.** Numbers are 1 to 99 and no sum is in two sets. The 10 train sums have a one-digit first number, 5 plus and 5 minus. In validation (300) and test (1,000), half have a one-digit first number, and half of each are minus. The interpolate questions are 35 or 36 from each kind.
- **`wsp/private/` is not in git.** It holds validation, test and the interpolate sample. Their sha256 are in `sets.sha256`, and `verify.py` checks them each time.
- **Scoring** uses `evaluate.greedy` in float32: an answer counts only if every piece matches.
- **The call log** is `wsp/fwd_log.jsonl`. The agent used 6 of 32 calls and submitted `618ba84b2af0061f`. It was told the starting model's validation score, 14.7%, at no cost.
- **Weights** are in `data/wsp/`, not in git. Full numbers for every run are in `results/`.
