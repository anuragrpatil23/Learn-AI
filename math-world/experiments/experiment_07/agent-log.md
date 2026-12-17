# Experiment 7, the agent's log: fixing 4+3 by editing the weights

Session w-learn-ai-53a2ea-agent, 2026-12-17. Layers, heads and neurons count from 0.

**Where it ended:** 14 neurons rewritten, 14,336 of the model's 31.7 million weights. The score on the 300 hidden validation sums went from 14.7% to 100%, using 6 of the 32 calls. Submitted as candidate `618ba84b2af0061f`.

**The hidden test, scored by the harness session after I submitted:** 100% of 1,000 tight sums (11.9% before) and 100% of the spaced ones. **But the fix does some harm.** On 2,000 DeepMind interpolate questions the score fell from 74.65% to 72.9%: 44 went from right to wrong, 9 from wrong to right. My own checks missed this; see "The harm I missed".

## What I used

- The weights, the code, the 10 training sums, and experiment 5's notes, including the circuit section. I worked from the notes. I did not use `neurons.json`, and opened `heads.json` only to see its format.
- **About 1,000 sums I wrote myself, not only the 10.** The fit needs the model's own inner state on "4 + 3" beside its state on "4+3", for many sums. It never used the right answers. This matters for the comparison with fine-tuning on 10 examples: the edit had more inputs, though no more labels.
- About 1,900 other questions I wrote, used to teach the new neurons when to stay shut.
- I did not open `wsp/private/`, `wsp/results/` or `wsp/build_sets.py`. My own checks include one-digit sums, and there are only 81 pairs per sign, so some of them are surely in the hidden sets too.
- No gradient training. The fits are ridge regression, cut to a few directions, then least squares for what each neuron writes.

## Step by step

1. **Asked the model sums in many spellings.** "4 +3" was right 72 of 72 and "4+ 3" 68 of 72. "4+3" was right 3 of 72. So it fails when digits touch the sign on both sides.
2. **Copied inner states from the spaced run into the tight one, place by place.** Only the "?" mattered in the early layers, and `<sep>` later. The sum is settled at the "?" in layers 1 to 3.
3. **Looked at the heads there.** In "4 + 3", heads 2.2 and 3.3 at the "?" look at the space before the sign. In "4+3" there is no such space, and they look at "What" and the "?" itself. The circuit session had found the same, and that the space carries the first number.
4. **Tried making the touching sign act as that space**, by adding the average difference between the two at the sign after layer 1. One-digit plus went from 0 to 94%, but one-digit minus only to 52%.
5. **Added a second correction at the end mark.** With both, minus was fixed too.
6. **Turned both into weights.** Each group of neurons has a gate that opens only in its own place. On about 46,800 other places the gate never came near opening (highest -6.1, where 0 is half way). Those places came from short questions, and the gate does open wrongly in long ones; see "The harm I missed". I overwrote the neurons that did least on my questions.
7. **Found a side effect and removed it.** The first 100% candidate made "What is -4+3?" worse: 13 of 72 right before, 2 after. I added such sums to the fit, and that form is now 72 of 72.
8. **Kept it off bare sums.** A version of step 7 changed "-2+23", with no words, from right to wrong. Bare sums are the one tight form the model was trained on, so the gates now stay shut there.

## What changed

| tensors | neurons | weights | what they do |
|---|---|---|---|
| `blocks.1.up.weight`, `blocks.1.down.weight` | 1734, 318, 862, 128, 319 | 5,120 | at a sign touching a digit: write what the space before a sign would have held |
| `blocks.2.up.weight`, `blocks.2.down.weight` | 1654, 254, 1809, 1353, 1233, 752, 1742, 446, 1614 | 9,216 | at the "?" or "." after such a sum: move its state to what it is in the spaced sum |

## The forward calls

| call | candidate | neurons (layer 1 + layer 2) | tight train | spaced train | validation |
|---|---|---|---|---|---|
| start | the model as it was | 0 | 10% | 100% | 14.7% |
| 1 | c04_2 | 1 + 5 | 100% | 100% | 100% |
| 2 | c44_2 | 5 + 5 | 100% | 100% | 100% |
| 3 | c01_2 | 1 + 2 | 100% | 100% | 92.7% |
| 4 | c02_2 | 1 + 3 | 100% | 100% | 100% |
| 5 | m04_2, with steps 7 and 8 | 1 + 5 | 100% | 100% | 100% |
| 6 | m48_2, with steps 7 and 8, **submitted** | 5 + 9 | 100% | 100% | 100% |

Validation could not separate the last candidates. I chose m48_2 over the smaller m04_2 on my own sums: "-47-35" forms and two-digit minus were better.

## My own checks on the submitted weights

| sums I wrote | before | after |
|---|---|---|
| tight, one to three digits, ten kinds averaged | 15% | 99.4% |
| "What is -4+3?", 72 sums | 13 | 72 |
| "-47-35" forms, 40 sums | not measured | 62% |
| spaced sums | 100% | 100% |
| bare tight sums, 600 | 486 | 486 (1 answer differs) |

**Harm, on short questions only:** of 3,920 other questions, 8 answers changed. Five went from wrong to right, such as "6+ 506"; three were wrong both times; none went from right to wrong. These are questions I wrote, not the project's test set.

### The harm I missed

The questions I wrote to teach the gates, and to check them, were nearly all short, with few composed ones. So the gates were never taught to stay shut in long questions.

The harness session found that switching off the 14 old neurons, without adding the new ones, keeps 41 of the 44 lost questions right. So the loss comes from the new neurons firing, not from what I overwrote.

I then tested that on 360 long questions of my own, from 9 patterns with several functions, steps or letters, and on 392 short ones (`gate_check.py`). In questions with no sign touching a digit:

| | short | long |
|---|---|---|
| questions where the layer 1 neurons fire (above 0.5) | 0 | 320 |
| questions where the layer 2 neurons fire (above 0.5) | 0 | 280 |
| answers changed by the edit | 0 of 392 | 76 of 360 |

They fire on brackets, letters and spaces, as strongly as 29.8. I counted changed answers here, not right and wrong ones. The likely remedy is to teach the gates on long questions too. I have not tried it, and the submission is final.

**Each half alone** (tight sums averaged): layer 1 only 59%, layer 2 only 46%, both 99.4%.

## Still broken

The fix covers one sum followed by "?" or ".". These were at or near 0 of 72 and still are: "What is (4+3)?", "Let x = 4+3. What is x?", "What is 4+3+5?", "What is 4+3*2?" (4), and a bare "4-3". They were not in the fit.

## What I think it teaches about the circuit

- **The missing space is a real cause, but not the whole of it.** One neuron standing in for the space fixes most plus sums by itself. The heads that read it needed no change.
- **The end mark goes wrong on its own account too, mostly for minus.** With the space replaced, most minus sums still fail until the end mark is corrected. My guess is that a sign touching a digit is read as belonging to the second number. I did not test that.
- **The repair is local.** The brackets and "Let x =" forms did not improve, so the fix mends one route and does not teach the model what a tight sum is.

## To remake it

From `math-world/`: `.venv-chat/bin/python experiments/experiment_07/agent/build.py 4 8 2 NAME` writes `data/wsp/NAME.pt`. I reran it from there and got identical weights.

- `fit.py`: the fits. `lib.py`, `corpus.py`: my sums and other questions.
- `harm.py SEED 0|1`, `parts.py`: the checks. `gate_check.py`: where the gates open in long questions, written after the hidden test. `patch_positions.py`, `patch_heads.py`, `try_writes.py`: steps 2 to 5.
