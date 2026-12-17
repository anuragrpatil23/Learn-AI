# Experiment 5 notes: what is inside the 30M maths model

One section per session. Brief and question: the vault's `experiment_05/`.

## The map (w-learn-ai-c03fc5-map, 2026-12-17)

Code: `interp/hooks.py` (one call returns everything inside the model), `map_units.py` and `head_detail.py` (heads and neurons), `head_cutout.py`, `rows.py`, `language_labels.py`, `neuron_test.py`. Outputs: `interp/out/map/`. `neurons.json` and `questions.json` are too big for git; `map_units.py` remakes them in about 90 seconds. Layers, heads and neurons count from 0, so "3.623" is layer 3, neuron 623.

To remake everything, run in this order: `map_units.py`, `head_cutout.py`, `finish_map.py`, `head_detail.py`, `language_labels.py`, `rows.py`, `neuron_test.py`.

### How it was measured

- Heads and neurons: 4,200 test questions (interpolate), 75 from each of the 56 kinds, read with their right answers. The head tables use 20 from each kind.
- A neuron's label comes from the 20 questions where it fires highest. It names the piece, the piece before or after, or the kind of place that fills at least 10 of those 20 and is rare elsewhere. 30 neurons also have a label written after reading their examples.
- Cutting a head means replacing its output by its average everywhere, on 560 questions. Uncut, 76.4% of these answers are right and the loss is 0.147 per answer piece.
- Check: `hooks.py` gives the same scores as `model.py` within 0.00006, and 60 stored neuron examples, recomputed, agreed within 0.005.

### The 354 rows

- In the two widest directions (13% and 9% of the spread), the outliers are rare pieces: "ninety", "twelve", "fifteen". The digits, operators, space and common letters sit close together in one corner. `<pad>` and capitals such as F, A and R have the same row, as if never trained on.
- Nearest rows make sense: "prime" and "composite" (0.90), "thousands" and "millions" (0.75), "+" and "-" (0.56). The space's nearest is "*" (0.39).
- **Digits: both a line and a circle, and neither is strong.** The widest direction runs with the digit's size, and the second splits odd from even. The third and fourth put 0 to 9 in order round a loop, with 9 next to 0. Size explains 19% of the digits' spread, where chance gives 11%. A circle of ten explains 30%, where chance gives 22%. The line and the circle overlap, so these do not add up.

### The 80 heads

- **Layer 0 head 0 is the number head.** A digit inside a number puts 99% of its attention on the earlier digits of that number. A number's first digit puts 94% on the piece just before it, so this head can see whether a space or a sign comes first. Cutting it raises the loss by 2.79, and right answers fall by 60 points.
- Next is layer 0 head 4, which looks at the same two places less sharply (loss up 0.71). Then layer 1 head 6 (0.36), where spaces look at the piece before them and digits look back along their number.
- Other heads that look back along a number: layer 1 heads 0 and 5, layer 2 heads 4 and 5, layer 4 head 7, layer 9 head 0.
- The heads that matter singly are early. No head from layer 4 on costs more than 0.09 when cut alone. That does not make them useless, because another head may cover for a missing one.
- From layer 3 on, most heads rest much of their attention on the first piece or other words ("Let", "What"). 26 of the 80 have no pattern that sets them apart from the average head.

### The 20,480 neurons

| what fills the top 20 | neurons |
|---|---|
| a kind of place (the second digit of a number, the space before a sign) | 8,771 |
| one piece | 4,032 |
| what came just before | 2,641 |
| what comes next | 2,242 |
| mixed, no label | 1,989 |
| hardly ever fires | 805 (703 in layer 0) |

- Early layers have the most neurons for one piece. "What comes next" is most common in layer 9 (627 of 2,048), where the model is about to write.
- 4,593 neurons have at least 12 of their top 20 in one kind of question.
- **The space is well represented:** 3,699 labels mention it, and the space before a sign, after a sign, before a number and after a number each have their own neurons.

### 4+3

- The sums are a+b, with a from 2 to 9 and b from 1 to 9. The first answer piece is right for 6% of them written "4+3" and 100% written "4 + 3". With a from 12 to 19, "15+3" is right for 74%, so tight two-digit sums also fail sometimes.
- Two neurons looked like an explanation. 3.623 fires on the decimal point in "0.7" and a little on the "+" of "4+3". 8.1640 fires on the second digit of a number and on the 3 of "4+3".
- **They are not the cause.** Setting either or both to its value from "4 + 3" leaves 6% right. Setting all 150 neurons that stand out most gives 19%.
- Setting every neuron at `<sep>` in layers 6 to 9 gives 100%. That is expected, because it copies in the finished answer, so it does not locate the cause.
- Heads whose attention differs most between the two spellings, none of them patched here: layer 1 head 0 ("+" looks at the 4: 74% tight, 2% spaced) and layer 8 head 3 (the 3 looks at the 4: 41% tight, 3% spaced).

### Limits

- A label describes the 20 strongest moments, not everything a neuron does. Most labels have not been tested by changing the neuron.
- "pushes" in `neurons.json` is only the neuron's direct effect on the scores, so it says little for early layers.
