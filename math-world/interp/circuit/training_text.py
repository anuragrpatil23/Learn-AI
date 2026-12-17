"""What sits around + and - in the training questions, counted over every question file."""
import collections, json, multiprocessing as mp, pathlib, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]
PAT = {
 "digit+digit": r"\d\+\d", "digit-digit": r"\d-\d", "digit +digit": r"\d \+\d", "digit -digit": r"\d -\d",
 "digit+ digit": r"\d\+ \d", "digit- digit": r"\d- \d", "digit + digit": r"\d \+ \d", "digit - digit": r"\d - \d",
 "**digit+ any": r"\*\*\d\+", "**digit- any": r"\*\*\d-", "**digit + ": r"\*\*\d \+ ", "letter+": r"[a-z]\+", "letter-digit": r"[a-z]-\d",
 ")+": r"\)\+", ")-": r"\)-", "start: What is N+N?": r"^What is -?\d+\+-?\d+\?$", "start: What is N-N?": r"^What is -?\d+-\d+\?$",
 "whole question N+N": r"^-?\d+\+-?\d+$", "whole question N-N": r"^-?\d+-\d+$", "whole question N + N": r"^-?\d+ \+ -?\d+$", "whole question N - N": r"^-?\d+ - -?\d+$",
 "space then -digit": r" -\d", "space then +digit": r" \+\d", "any digit then sign, no space": r"\d[+-]", "What is D + or - ...": r"^What is \d [+-] ", "What is -D": r"^What is -\d",
 "What is N + N?": r"^What is -?\d+ \+ -?\d+\?$", "What is N - N?": r"^What is -?\d+ - -?\d+\?$"}
C = {k: re.compile(v) for k, v in PAT.items()}
def one(f):
    c, ex = collections.Counter(), {}
    with open(f) as h:
        for i, q in enumerate(h):
            if i % 2: continue
            q = q.rstrip("\n"); c["questions"] += 1
            for k, p in C.items():
                if p.search(q):
                    c[k] += 1; ex.setdefault(k, q)
    return Path(f).stem, c, ex
if __name__ == "__main__":
    tot, kinds, exs = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(dict)
    with mp.Pool(10) as p:
        for k, c, ex in p.imap_unordered(one, sorted(map(str, (R/"data/mathematics_dataset-v1.0").glob("train-*/*.txt")))):
            tot.update(c)
            for a, n in c.items(): kinds[a][k] += n
            for a, q in ex.items(): exs[a].setdefault(k, q)
    out = {a: dict(questions=tot[a], kinds=kinds[a].most_common(6), examples=[exs[a][k] for k, _ in kinds[a].most_common(4) if k in exs[a]]) for a in ["questions", *PAT]}
    (R/"interp/out/circuit/training_text.json").write_text(json.dumps(out, indent=1))
    for a, o in out.items(): print(f"{a:32}{o['questions']:>12,}", o["kinds"][:3], [e[:90] for e in o["examples"][:3]])
