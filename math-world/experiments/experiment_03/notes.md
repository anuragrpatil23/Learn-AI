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
