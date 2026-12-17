
## 001, at step 280 (0.1% of the run)

- **Saw:** Nothing yet: this one is a planned test, sent before the first snapshot.
- **Concluded:** A mix that names a kind that doesn't exist should be refused, and the lr beside it should not be applied either.
- **Did:** {"mix": {"arithmetic__no_such_kind": 2}, "lr": 0.5}
- **Channel:** practice
- **Why:** Planned mistake, to see that a wrong instruction changes nothing.
- **By:** tender
- **Not applied, nothing changed:** ValueError: not a kind, a cell or a loaded pool: ['arithmetic__no_such_kind']

## 002, at step 3,820 (0.8% of the run)

- **Saw:** Step 3,500: 27.5% of probes right. Sums of two numbers 30.4%, sums of many numbers with brackets 4.4% (easy ones 7.1%). Its replies to the long sums are often a small negative number with the wrong size: 30 - (13 - 15 - -17) got -1, right is 15. numbers__place_value is already at 100%.
- **Concluded:** Adding two numbers is only half formed, so carrying a running total through brackets has little to stand on. It's too early to say whether the long sums need help or only more time.
- **Did:** {"mix": {"pool:sums_level2": 0.02, "arithmetic__add_or_sub": 2, "numbers__place_value": 0.5}, "add_pools": ["sums_level2"]}
- **Channel:** practice
- **Why:** The trial needs a pool and a mix followed. The least wasteful way: short sums of many numbers (4 or 5) at 2 in 100, twice the two-number sums they rest on, half of place_value, which is learnt. I expect arithmetic__add_or_sub and add_sub_multiple|easy to be a little higher at the next snapshot, though they would rise anyway, so this trial can't show the mix did it.
- **By:** tender

## 003, at step 7,270 (1.6% of the run)

- **Saw:** Step 7,000: 38.4% of probes right, up from 27.5%. Two-number sums went from 30.4% to 69.6%, the second largest kind-level rise being the same sums in other bases (28.8% to 61.6%), which I did not boost. Long sums 4.4% to 10.0%, and the pool's own probes 23.6%. Its long-sum answers are now close but wrong (right 3, wrote 2; right -24, wrote -23). One-digit a-b written tight is 5.3% against 90.7% spaced, the only spelling that did not improve.
- **Concluded:** Adding two numbers is forming, and sums in other bases rose almost as much without a boost, so I can't credit the mix. Long sums look like right method, inexact arithmetic. place_value stayed at 100% on half its share.
- **Did:** edit mlp_out_last.py
- **Channel:** insight
- **Why:** A planned test of the edit channel, not a fix: the last block's MLP writes 2% stronger. I have no evidence it helps. I expect no visible change in accuracy at the next snapshot, beyond what training brings.
- **By:** tender
- **Edited:** blocks.9.down.weight, 1,048,576 values, moved 0.8934 of its length 44.67

## 004, at step 10,790 (2.3% of the run)

- **Saw:** Step 10,500: 45.0% of probes right, up from 38.4%. Two-number sums 85.2% (from 69.6%), long sums 18.8% (from 10.0%), the pool's probes 35.6% (from 23.6%). Tight one-digit a-b went from 5.3% to 66.7% with no instruction aimed at it. No harm visible from the 2% edit.
- **Concluded:** Nothing here calls for going back: the model is better at almost everything than at 7,000. Tight a-b also shows that a gap at one snapshot can close by itself by the next.
- **Did:** {"rollback": 7000}
- **Channel:** practice
- **Why:** Planned test of the rollback, against what I would choose. I expect the training loss to jump back to about its level at step 7,000 and the next snapshot to score near this one's, not higher.
- **By:** tender

## 005, at step 10,800 (2.3% of the run)

- **Saw:** The rollback just before this one.
- **Concluded:** Its weights have to be read to know they are snapshot 7,000's.
- **Did:** edit nothing.py
- **Channel:** insight
- **Why:** An edit that adds zero, so the job writes the weights down right after the rollback. It changes nothing.
- **By:** tender
- **Edited:** blocks.9.down.weight, 0 values, moved 0 of its length 43.21

## 006, at step 14,200 (3.0% of the run)

- **Saw:** Step 14,000: 44.2% of probes right against 45.0% at step 10,500, as I expected after the rollback: this model has had about 6,700 useful steps since 3,500 less the 3,800 thrown away. The pool's probes are at 28.8% against 35.6%, two-number sums 84.8% against 85.2%.
- **Concluded:** About 3,800 steps of reading were spent on getting back to the same place, which is the price of a rollback when nothing was wrong.
- **Did:** nothing
- **Channel:** none, a note
- **Why:** A note: nothing to change in the last minutes of the trial.
- **By:** tender

## 007, at step 14,360 (3.1% of the run)

- **Saw:** A mistake in my note 006: its count of useful steps is wrong.
- **Concluded:** The rollback at step 10,790 went back to step 7,000, so 3,790 steps were thrown away, and the model at step 14,000 has had 10,210 steps of training, against 10,500 at snapshot 3. That fits its slightly lower score.
- **Did:** nothing
- **Channel:** none, a note
- **Why:** A correction, nothing else.
- **By:** tender
