"""The word menu for the DeepMind Mathematics Dataset v1.0 (learn-ai experiment 3).

Cutting rule (Anurag, 2026-12-08):
  - a run of two or more letters that is a template word is one piece;
  - every other letter is its own piece. Letter strings that are not words sit in
    three places only, and there they are always cut into single letters:
      * probability kinds: the letter bag after "from " ("... from vvafvvv?"),
        and the letters after "sequence " ("prob of sequence ss");
      * base kinds (arithmetic__add_or_sub_in_base, numbers__base_conversion):
        numbers in bases above 10 use the letters a to f ("7a79", "fa"); no
        template word in those kinds is made only of a to f;
  - every digit is its own piece;
  - every other character, the space included, is its own piece.
The text is put back together exactly by joining the pieces.

Special pieces: <pad>=0, <end>=1 (after each answer), <sep>=2 (between question and
answer). Then single characters, then words, in a fixed sorted order.

Usage:
  python menu.py build <dataset dir> <out menu.json>   # count the training set, freeze the menu
  python menu.py check <dataset dir> <menu.json>       # cut every test question, report unknowns
"""
import collections, json, multiprocessing as mp, pathlib, re, sys

RUN = re.compile(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9]", re.S)
BAG = re.compile(r"(?<=from )[a-z]+(?=[?.]|$)|(?<=sequence )[a-z]+")
HEX = re.compile(r"^[a-f]+$")
BASE_KINDS = ("arithmetic__add_or_sub_in_base", "numbers__base_conversion")
SPECIAL = ["<pad>", "<end>", "<sep>"]


def kind_of(path):
    return pathlib.Path(path).stem


def letter_spans(text, kind):
    """Spans (start, end) of letter runs that must be cut into single letters."""
    if kind.startswith("probability__"):
        return {(m.start(), m.end()) for m in BAG.finditer(text)}
    return set()


def runs(text, kind):
    """Yield (piece, is_word_candidate). Word candidates are letter runs of 2+ outside forced spans."""
    forced = letter_spans(text, kind)
    base = kind.startswith(BASE_KINDS)
    for m in RUN.finditer(text):
        p = m.group()
        if len(p) > 1 and p.isalpha():
            if (m.start(), m.end()) in forced or (base and HEX.match(p)):
                yield from ((c, False) for c in p)
            else:
                yield p, True
        else:
            yield p, False


def cut(text, kind, words):
    """Cut text into pieces; a word candidate not in `words` is cut into letters."""
    out = []
    for p, cand in runs(text, kind):
        if cand and p not in words:
            out.extend(p)
        else:
            out.append(p)
    return out


def _count_file(path):
    kind = kind_of(path)
    words, chars = collections.Counter(), collections.Counter()
    q_pieces = a_pieces = n = 0
    with open(path) as f:
        lines = f.read().splitlines()
    for i in range(0, len(lines) - 1, 2):
        for j, text in enumerate((lines[i], lines[i + 1])):
            k = 0
            for p, cand in runs(text, kind):
                (words if cand else chars)[p] += 1
                k += 1
            if j == 0:
                q_pieces += k
            else:
                a_pieces += k
        n += 1
    return str(path), words, chars, n, q_pieces, a_pieces


def build(root, out):
    files = sorted(pathlib.Path(root).glob("train-*/*.txt"))
    words, chars = collections.Counter(), collections.Counter()
    per_kind_words = collections.defaultdict(set)
    n = qp = ap = 0
    with mp.Pool() as pool:
        for path, w, c, k, q, a in pool.imap_unordered(_count_file, files):
            words.update(w); chars.update(c)
            per_kind_words[kind_of(path)].update(w)
            n += k; qp += q; ap += a
    singles = sorted(set(chars) | {ch for w in words for ch in w})
    vocab = SPECIAL + singles + sorted(words)
    menu = {
        "rule": __doc__.split("Special pieces")[0].strip(),
        "dataset": "dat-ba8885 (mathematics_dataset-v1.0, train-easy + train-medium + train-hard)",
        "pieces": vocab,
        "words": {w: words[w] for w in sorted(words)},
        "counts": {"questions": n, "question_pieces": qp, "answer_pieces": ap,
                   "pieces_per_question": round((qp + ap) / n, 2),
                   "with_sep_and_end": round((qp + ap) / n + 2, 2)},
        "words_per_kind": {k: len(v) for k, v in sorted(per_kind_words.items())},
    }
    pathlib.Path(out).write_text(json.dumps(menu, indent=1))
    print(json.dumps({k: menu[k] for k in ("counts",)}, indent=1), len(vocab), "pieces,", len(words), "words")


def load(menu_path):
    menu = json.loads(pathlib.Path(menu_path).read_text())
    pieces = menu["pieces"]
    return pieces, {p: i for i, p in enumerate(pieces)}, set(menu["words"])


def check(root, menu_path):
    pieces, index, words = load(menu_path)
    unknown = collections.Counter()
    unseen_words = collections.Counter()
    for f in sorted(pathlib.Path(root).glob("*/*.txt")):
        if f.parent.name.startswith("train"):
            continue
        kind = kind_of(f)
        for text in f.read_text().splitlines():
            for p, cand in runs(text, kind):
                if cand and p not in words:
                    unseen_words[p] += 1
            for p in cut(text, kind, words):
                if p not in index:
                    unknown[p] += 1
    print("unknown pieces:", dict(unknown.most_common(20)))
    print("letter runs not in the word list (cut into letters):", dict(unseen_words.most_common(20)))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "check":
        check(sys.argv[2], sys.argv[3])
