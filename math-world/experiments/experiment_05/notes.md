# Experiment 5 notes: what is inside the 30M maths model

One section per session. Brief and question: the vault's `experiment_05/`.

## The map (w-learn-ai-c03fc5-map, 2026-12-17)

Code: `interp/hooks.py` (one call returns everything inside the model), `map_units.py` and `head_detail.py` (heads and neurons), `head_cutout.py`, `rows.py`, `language_labels.py`, `neuron_test.py`, `neuron_question_mark.py`. Outputs: `interp/out/map/`. `neurons.json` and `questions.json` are too big for git; `map_units.py` remakes them in about 90 seconds. Layers, heads and neurons count from 0, so "3.623" is layer 3, neuron 623.

To remake everything, run in this order: `map_units.py`, `head_cutout.py`, `finish_map.py`, `head_detail.py`, `language_labels.py`, `rows.py`, `neuron_test.py`, `neuron_question_mark.py`.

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
- Heads whose attention differs most between the two spellings, not patched here: layer 1 head 0 ("+" looks at the 4: 74% tight, 2% spaced) and layer 8 head 3 (the 3 looks at the 4: 41% tight, 3% spaced).
- **Those heads turned out not to matter.** The circuit session patched every head at the sign and at the second number, and none of them fixes anything. The failure is settled at the "?", a place the neuron test above did not try. See "The circuit for 4+3".
- **Layer 3's neurons at the "?" can carry the whole fix, and it is spread over tens of them** (`neuron_question_mark.py`). The neurons were ranked on 40 of the 81 one-digit plus sums and tested on the other 41, by copying their values from "4 + 3". First answer piece right:

| copied at the "?" | right |
|---|---|
| nothing | 7% |
| the best single neuron | 15% |
| top 5 | 41% |
| top 10 | 68% |
| top 20 | 76% |
| top 50 | 98% |
| all 2,048 | 100% |
| 200 at random | 12% |

- So there is no single "first number" neuron. The circuit session gets 80% for all of layer 3's neurons, on a wider set that also has minus and "Calculate".
- Neuron 3.623, the decimal-point one, is seventh in that ranking. At the "?" it is on in "4+3" (1.46) and off in "4 + 3" (-0.07). Copying it alone fixes nothing.

### Limits

- A label describes the 20 strongest moments, not everything a neuron does. Most labels have not been tested by changing the neuron.
- "pushes" in `neurons.json` is only the neuron's direct effect on the scores, so it says little for early layers.

## The app (w-learn-ai-c03fc5-app, 2026-12-17)

**To open it:** run `interp/app/run.sh` from `math-world/`. It loads the 30M model on the laptop's GPU, then opens http://127.0.0.1:8130. Ctrl-C stops it. It needs a browser with WebGL 2.

Files in `interp/app/`: `server.py` (Python standard library only), `page.html` (the 3D page), `three.min.js` (r128, from the vault's shared copy), `flat.html` (an earlier flat view, served at `/flat`; never checked in a browser), `run.sh`.

- **What is real and what is drawn.** Every light is an activation from the model. The outer body and its folds are drawn and carry no data. The model reads all the question's pieces at once; the page shows them one after another, slowed down.
- **Brightness** is fixed per layer. Full brightness is the level 1 neuron in 1,000 passes over 10 training questions, so two scans can be compared by eye.
- **Views.** Structure puts a layer's neurons in stored order, which has no meaning. Function uses `out/app/layout_function.json` (w-learn-ai-c03fc5-layout). Slices lays the ten layers flat; it is not three cuts through the volume.
- **Contrast.** The pieces of the two questions are paired in order (`pair()` in `server.py`). A piece only one question has is left dark. Heads show the size of the difference between the two outputs, with no direction.
- **Stimulus families** (spacing, digits, operators, length). A neuron's response is its peak over the question's pieces and `<sep>`.
- **"What each layer would write"** reads the stream after each block through the model's final norm and output rows.

- **Circuit** lights the seven heads in `out/circuit/units.json`. The tour's tenth step shows head 2.2 at the "?": amber threads for "4 + 3", blue for "4+3".
- **Hovering a region** says "More on: ...", because often only 10 to 30% of its neurons follow the thing it is named after.

Checked: the six spellings of 4+3 and the like give the answers in the experiment's table; activations and attention match `hooks.py` exactly; before the first missing space the two questions' activations are identical. It ran at 60 frames a second at 3000 x 1800 on the M5 Max.

"4 + 3" against "4+3", at `<sep>`: the two streams are 20% apart after layer 0, 53% after layer 6 and 125% after layer 9, as a share of their average length. From layer 7 on, the layers would write 7 for one and 3 for the other. This shows where the answers part, not what causes it.

## The circuit for 4+3 (w-learn-ai-c03fc5-circuit, 2026-12-17)

**In one sentence:** in "4 + 3" the model copies the first number onto the space after it, and the "?" collects it from that space; "4+3" has no such space, so the "?" never gets the first number in the form it needs, and the model answers as if asked only "+3".

Code: `interp/circuit/`. Outputs: `interp/out/circuit/`. Layers and heads count from 0, so head 2.5 is layer 2, head 5. "Dropped" means the answer to 0 (sign) second number. Run each script with `.venv-chat/bin/python` from `math-world/`. `causes.py` takes `a` or `b`, and `carry.py` takes `"4 + 3"`, `"15 + 3"`, `"15+3"` or `pieces`, so the parts can run side by side.

### How often it fails

"What is ...?", share right (share dropped). One-digit sums are all 81 pairs; the others are 270 to 300 pairs.

| first x second digits | sign | 4 + 3 | 4 +3 | 4+ 3 | 4+3 |
|---|---|---|---|---|---|
| 1 x 1 | + | 1.00 | 1.00 | 0.94 (0.03) | 0.04 (0.94) |
| 1 x 1 | - | 1.00 | 1.00 | 0.33 (0.53) | 0.00 (0.99) |
| 2 x 1 | + | 1.00 | 1.00 | 1.00 | 0.50 (0.03) |
| 2 x 1 | - | 1.00 | 1.00 | 0.66 (0.06) | 0.01 (0.58) |
| 3 x 1 | + | 1.00 | 1.00 | 1.00 | 0.89 (0.00) |
| 3 x 1 | - | 1.00 | 1.00 | 0.90 (0.00) | 0.01 (0.00) |

- **The two-digit case is not safe.** "15+3" works, but half of such sums with plus are wrong, and nearly all with minus.
- The space before the sign is the one that matters. It is not a complete cure: with a three-digit second number, "4 -385" is right 71% of the time.
- A bare "4+3" with no "What is" is right 96% of the time. A bare "9-2" is never right.

### What the training text holds (all 111,999,888 training questions)

- A digit touching a plus occurs in 91,300 questions. All are bare sums from one kind (`arithmetic__add_or_sub`), such as "0.3+0.0542", and none has words around it. In 4,810 of them the first number is a single digit.
- A digit touching a minus never occurs.
- So the model does well on the one tight form it was shown, and fails on the tight forms it never saw.
- The end-of-an-exponent idea is ruled out as a source: an exponent touching a sign ("x**2+") never occurs either.

### Patching

317 of 324 one-digit pairs ("What is" and "Calculate", plus and minus) are right with spaces and dropped without. Shares below are of those 317. "Fix" copies from the spaced run into the tight one. "Break" copies the other way and counts dropped answers.

| patch | fix | break |
|---|---|---|
| end mark ("?" or "."), everything entering layer 2 | 0.31 | 0.03 |
| end mark, everything entering layer 3 | 0.97 | 0.20 |
| end mark, everything entering layer 4 | 0.99 | 0.36 |
| `<sep>`, everything entering layer 8 | 0.74 | 0.47 |
| first number, sign or second number, any layer | at most 0.04 | 0.00 |
| end mark, head 2.2 alone | 0.47 | 0.00 |
| end mark, head 3.3 alone | 0.33 | 0.00 |
| end mark, heads 2.2 and 3.3 together | 0.86 | 0.10 |
| end mark, all heads of layers 1 to 3 | 0.98 | 0.41 |
| end mark, the same without 1.4, 2.2, 3.3, 3.7 | 0.15 | 0.00 |
| end mark, the neurons of layer 3 | 0.80 | 0.14 |

Breaking is harder than fixing: spoiling one part often gives some other wrong answer, or other parts cover for it.

### The path of the first number in "4 + 3"

Swap one piece's state for the same piece's state in a sum with another first number, and see whether the answer follows the new number:

| entering layer | the 4 | the space after it | end mark | `<sep>` |
|---|---|---|---|---|
| 2 | 0.99 | 0.00 | 0.00 | 0.00 |
| 3 | 0.03 | 0.91 | 0.00 | 0.00 |
| 4 | 0.00 | 0.00 | 0.93 | 0.00 |
| 8 | 0.00 | 0.00 | 0.01 | 0.51 |

- **The 4 to the space, in layer 2.** Head 2.5 at the space puts 95% of its attention on the first number. Swapping that head alone moves 33% of answers.
- **The space to the end mark, in layer 3.** At the end mark, head 2.2 puts 93% of its attention on that space and head 3.3 puts 97%. Swapping head 3.3 alone moves 38% of answers, 2.2 and 3.3 together 51%, and all of layer 3's heads 86%.
- **The end mark to `<sep>`, in layers 6 and 7.** Heads 6.2 and 7.1 look at the end mark (88% and 69%).
- In "4+3", heads 2.2 and 3.3 spread out over "What", "is", the sign and the end mark itself.

Three tests that the space itself is what matters:

- Stop only the end mark from looking at the space before the sign: "4 + 3" falls from 1.00 to 0.36. Blocking the space after the sign changes nothing.
- Open a gap where the spaces would be, without adding pieces: "4+3" reaches only 0.19. Keep the spaces but close their gaps: "4 + 3" stays at 1.00. So it is the piece, not the distance.
- Overwrite the tight sum's sign with the state of the space from "4 + 3", entering layer 2: 0.82 right (324 sums). Overwriting the 4 the same way, entering layer 3, gives 0.77. The copied state already holds the first number, so this shows the end mark can use it from there.

### Probes (chance 0.11)

- The first number can be read at the end mark and at `<sep>` from layer 2 on in both forms (0.96 to 1.00). **So "4+3" does not erase the first number.**
- A reader trained on the spaced form scores only 0.22 to 0.37 at the end mark of the tight form, from layer 2 on. The number is there, but written differently.
- "Is this piece a space" is readable at every layer (chance 0.5): 1.00 at the start, falling slowly to 0.91 at the end.

### Why one digit and not two

Not settled. A likely part of it: two-digit numbers rely less on the space. Swapping the first number's own digits entering layer 3 still moves 41% of answers in "15+3" and 44% in "15 + 3", against 3% in "4 + 3". Head 3.7 looks at the last digit of a two-digit number, 94% in "15 + 3" and about 20% in "15+3". "04+3" fails like "4+3", so having two digits is not enough by itself.

### Shown, and guessed

- **Shown:** the failure is settled at the end mark in layers 1 to 3; the first number reaches it through the space before the sign in one-digit sums; the missing piece matters and the distance mostly does not; the number is still readable in the tight form; the training text has no tight sum inside a sentence and no tight minus at all.
- **Guessed, from the training counts:** the model leans on the space because a space followed every first number in nearly all the sums it read.
- **Kai's guess (learn-ai-63), not proved:** "-2" touching its sign is read as a negative number, so "9-2" becomes "-2". In its favour, "What is -2?" gives -2 and "What is +3?" gives 3, the same as the dropped answers. But "9 -2" is always right for one-digit sums, so an attached sign alone does not cause it.

### Not finished

- The neurons of layer 3 at the end mark matter together (0.80). The map session followed this up on "What is" sums with plus: the fix is spread out, with 15% right from the best single neuron, 68% from the top 10 and 98% from the top 50 (`interp/neuron_question_mark.py`). What those neurons compute is not traced.
- The two-digit path is only partly traced.
- Only the 30M model was looked at.

## Superposition: sparse autoencoders (w-learn-ai-c03fc5-sae, 2026-12-17)

**In one paragraph:** the features are mostly packed together, and a minority have a neuron to themselves. Each layer has 2,048 MLP neurons. Given room for 4,096 features, the autoencoder used nearly all of them on every layer tried (4,073 on layer 1, 4,094 on layer 5, 3,977 on layer 8). Only 1% of the features on layer 1, 15% on layer 5 and 9% on layer 8 point along a single neuron. In a test where every neuron really was its own feature, the same method put 39% on a single neuron, and where the axes meant nothing it put 0%. The middle feature is spread over about 71 neurons on layer 1, 14 on layer 5 and 18 on layer 8. At 8,192 features about 31% of layer 5's neurons, 19% of layer 8's and 2% of layer 1's have a feature of their own. Asking the question the other way gives the same answer: of 31 plain facts about a piece of text, such as "this is a plus", no single neuron picks out any of them well, while all the neurons of a layer read together pick out 14 to 26 of them.

Code: `interp/sae.py` (training), `sae_count.py` (counts, labels, known facts), `sae_use.py` (two checks inside the model), `sae_summary.py` (the table). Run with `.venv-train/bin/python` and `DYLD_LIBRARY_PATH` unset; `interp/out/sae/run.sh` and `control.sh` train everything. Outputs: `interp/out/sae/`, starting with `summary.json`. Autoencoder weights: `data/interp/sae/` (not in git). Layers, neurons and features count from 0.

### How it was measured

- 809,910 pieces from 14,814 random training questions, all 56 kinds. Counts use a separate 210,209 pieces.
- The first piece of each question is left out. Its residual stream is about 6 times longer than the others' (108 against 17 on layer 5) and would swamp the fit.
- An autoencoder rewrites a layer's numbers as a sum of at most 32 learnt directions ("features") per piece. Trained on layers 1, 5 and 8, on the MLP neurons and on the residual stream, 1,500 steps of 4,096 pieces each.
- "On one neuron" means at least 80% of the feature's direction (squared) lies on one neuron. "Spread over n neurons" is 1 / (sum of the squared shares): 1 for a single neuron, n for an even spread over n.

### Are the autoencoders any good?

"Loss kept" puts the rebuilt numbers back into the model: 1.00 is as good as the real ones, 0 is as bad as fixing the layer at its average.

| layer, place | features | in use | spread explained | loss kept |
|---|---|---|---|---|
| 1 neurons | 2,048 | 2,048 | 0.94 | 0.989 |
| 1 neurons | 4,096 | 4,073 | 0.96 | 0.994 |
| 5 neurons | 2,048 | 2,048 | 0.84 | 0.914 |
| 5 neurons | 4,096 | 4,094 | 0.87 | 0.946 |
| 8 neurons | 2,048 | 2,043 | 0.88 | 0.971 |
| 8 neurons | 4,096 | 3,977 | 0.90 | 0.983 |
| 1 neurons | 8,192 | 7,728 | 0.98 | 0.998 |
| 5 neurons | 8,192 | 8,114 | 0.88 | 0.944 |
| 8 neurons | 8,192 | 6,916 | 0.91 | 0.986 |
| 1 residual | 1,024 | 1,024 | 0.95 | 0.994 |
| 1 residual | 4,096 | 4,086 | 0.98 | 0.999 |
| 5 residual | 1,024 | 1,024 | 0.86 | 0.980 |
| 5 residual | 4,096 | 4,096 | 0.92 | 0.994 |
| 8 residual | 1,024 | 1,024 | 0.84 | 0.995 |
| 8 residual | 4,096 | 4,096 | 0.89 | 0.997 |
| 1 residual | 8,192 | 7,819 | 0.99 | 0.999 |
| 5 residual | 8,192 | 8,190 | 0.93 | 0.996 |
| 8 residual | 8,192 | 8,192 | 0.90 | 0.998 |

### Features against neurons (4,096 features, 2,048 neurons)

| layer | on one neuron | over more than 10 | over more than 100 | middle feature spread over |
|---|---|---|---|---|
| 1 | 0.7% (28 neurons) | 90% | 37% | 71 neurons |
| 5 | 15% (619 neurons) | 55% | 15% | 14 neurons |
| 8 | 9% (357 neurons) | 63% | 9% | 18 neurons |
| control: each neuron its own feature (layer 5, every neuron's values dealt to random pieces) | 39% (1,012 neurons) | 19% | 2% | 2.5 neurons |
| control: axes mean nothing (layer 5, turned to random axes) | 0% | 100% | 100% | 686 neurons |

- The features do lean on the neurons: 14 is far from 686. So a typical feature is a small group of neurons, not a direction unrelated to them.
- By firing pattern instead of direction, 396 of layer 5's 4,094 features track one neuron closely (correlation 0.9 or more), and 70 on layer 1 and 400 on layer 8.
- **The neurons with a feature of their own stop growing in number as the dictionary grows.** This count depends least on the size we chose:

| layer | 2,048 features | 4,096 | 8,192 | share of the 2,048 neurons, at 8,192 |
|---|---|---|---|---|
| 1 | 15 | 28 | 51 | 2% |
| 5 | 412 | 619 | 638 | 31% |
| 8 | 248 | 357 | 380 | 19% |

  (Layer 1 is still growing, from very few.) The share of features on one neuron falls with size for the same reason: at 8,192 it is 0.7%, 8% and 6%, and the middle feature is spread over 84, 36 and 34 neurons.
- **The number of features in use is a floor, not a count.** Every dictionary filled up, and the control with random axes also used 3,601, so "twice as many features as neurons" is partly the size we chose.

### 31 known facts, one neuron against the whole layer

The score is F1: 1 means it fires on exactly the right pieces. The neuron and its threshold were chosen on half the text and scored on the other half. "Whole layer" is one straight-line reading of every neuron.

| layer's neurons | best single neuron, mean | best learnt feature, mean | whole layer, mean | facts at 0.8 or more: neuron / feature / whole layer |
|---|---|---|---|---|
| 1 | 0.47 | 0.42 | 0.88 | 0 / 0 / 26 |
| 5 | 0.37 | 0.33 | 0.74 | 0 / 0 / 14 |
| 8 | 0.40 | 0.36 | 0.72 | 0 / 0 / 14 |

The learnt features do no better than neurons here. Broad facts such as "a digit" are split over many narrower features, which is also why this table can't prove packing by itself. Per fact: `known_L1.json`, `known_L5.json`, `known_L8.json`.

### What the features are about

Labels come from a fixed list of descriptions (the piece, its neighbours, the kind of question, the place in a number, and so on), each scored by F1 on the feature's strong firings. At 0.7 or more, only 152, 67 and 82 of the MLP features have a label (layers 1, 5, 8), and 685, 223 and 141 of the residual ones. The rest are narrower than the list, or mixed. Feature 1586 of layer 5's MLP fires on double spaces and, hardest of all, on a few decimal digits. Every feature's label and five examples are in `features_<layer>_<place>_4096.json`.

| about | layer, place | feature | label | fit |
|---|---|---|---|---|
| a number | 5 residual | 3534 | "7" as the first digit of a number | 0.97 |
| place in a number | 1 residual | 2764 | third digit of a number | 0.75 |
| place in a number | 1 neurons | 1971 | fourth digit of a number (neuron 1.766, correlation 0.94) | 0.69 |
| operator | 1 residual | 346 | plus | 1.00 |
| operator | 1 residual | 3801 | minus at the start of an answer | 0.91 |
| space | 1 residual | 3872 | the space after a minus | 0.90 |
| space | 1 residual | 1252 | the space after a digit | 0.37 |
| space | 5 residual | 1708 | the space just before "is" | 0.91 |
| first number | 5 neurons | 1744 | a digit of the question's first number (neuron 5.1393, correlation 0.96) | 0.48 |
| first number | 5 residual | 1542 | second digit of the question's first number | 0.56 |

- Places in a number are counted from the left. True place value (ones, tens) can't be known while reading a question, because the model hasn't seen where the number ends. No clean feature for it turned up.
- No feature means "first number in a sum" cleanly. The best on layer 5 scores 0.33. Sums are only 0.6% of the pieces, so this test is weak.

### The features in "4+3"

All 81 one-digit sums, "What is 4 + 3?" (right 1.00) against "What is 4+3?" (right 0.04). Features from the residual stream, 4,096 per layer.

- **At the "?", entering layer 6, the fix takes many features at once.** Giving the tight question's "?" every feature value from the spaced one makes all 81 right. The single best feature among the ten that differ most gets 0.10 right. The 10 that differ most, together, get 0.27; 20 get 0.79; 50 get 1.00. About 54 features differ per sum.
- After layer 1 the same swap at the "?" gets 0.54, against 0.84 when the whole residual stream is copied, so layer 1's autoencoder loses something that matters here. After layer 8 the swap does nothing, because the "?" has already been read by then.
- Swapping features at the sign or the second number helps little on any layer (0.12 right at most). This agrees with the circuit section.
- Taking away any one of the 12 strongest features on the space after the first number changes no answer, on any of the three layers.

### Not finished

- The controls were run on layer 5 at 4,096 features only. The labels, known facts and 4+3 checks also use the 4,096 size.
- One random start per autoencoder, so how much the counts move between starts isn't known.
- Labels were checked by eye only for a few dozen features.
