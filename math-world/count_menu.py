"""Count the menu (vocabulary) of the DeepMind Mathematics Dataset under the word menu.

Cutting rule: a run of two or more letters is one word; a lone letter is a letter;
every digit is its own piece; every other character (space included) is a symbol.
The text can be put back together exactly from the pieces.

Usage: python count_menu.py <dataset dir> [--limit N]   (N questions per file, default all)
Files hold alternating lines: question, answer.
"""
import collections, json, pathlib, re, sys

PIECE = re.compile(r"[A-Za-z]{2,}|[A-Za-z]|[0-9]|[^A-Za-z0-9]", re.S)


def cut(text):
    return PIECE.findall(text)


def kind(p):
    if len(p) > 1:
        return "word"
    if p.isalpha():
        return "letter"
    if p.isdigit():
        return "digit"
    return "symbol"


def main():
    root = pathlib.Path(sys.argv[1])
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    counts = collections.Counter()
    per_split = collections.defaultdict(lambda: {"questions": 0, "pieces": 0, "q_pieces": 0, "a_pieces": 0})
    per_area = collections.defaultdict(collections.Counter)
    for f in sorted(root.glob("*/*.txt")):
        split, area = f.parent.name, f.stem.split("__")[0]
        lines = f.read_text().splitlines()
        pairs = list(zip(lines[0::2], lines[1::2]))
        if limit:
            pairs = pairs[:limit]
        s = per_split[split]
        for q, a in pairs:
            qp, ap = cut(q), cut(a)
            assert "".join(qp) == q and "".join(ap) == a
            counts.update(qp)
            counts.update(ap)
            per_area[area].update(p for p in qp + ap if kind(p) == "word")
            s["questions"] += 1
            s["q_pieces"] += len(qp)
            s["a_pieces"] += len(ap)
            s["pieces"] += len(qp) + len(ap)
    by_kind = collections.Counter(kind(p) for p in counts)
    out = {
        "menu_size": len(counts),
        "menu_by_kind": dict(by_kind),
        "splits": {k: dict(v, pieces_per_question=round(v["pieces"] / max(v["questions"], 1), 1)) for k, v in per_split.items()},
        "words_per_area": {a: len(c) for a, c in sorted(per_area.items())},
        "top_words": [w for w, _ in collections.Counter({p: c for p, c in counts.items() if kind(p) == "word"}).most_common(60)],
        "rare_words": sorted(p for p, c in counts.items() if kind(p) == "word" and c < 5),
        "symbols": sorted(p for p in counts if kind(p) == "symbol"),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
