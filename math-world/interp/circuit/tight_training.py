"""The tight a+b questions in the training text: how long is the first number?"""
import collections, json, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; c = collections.Counter(); n = 0; full = collections.Counter()
for f in (R/"data/mathematics_dataset-v1.0").glob("train-*/arithmetic__add_or_sub.txt"):
    for q in f.read_text().splitlines()[::2]:
        m = re.search(r"(-?[\d.]+)\+(-?[\d.]+)", q)
        if m:
            n += 1; a, b = m.groups(); full["whole question" if m.group() == q else q[:m.start()] + "#"] += 1
            c["one digit first" if re.fullmatch(r"\d", a) else "two digits first" if re.fullmatch(r"\d\d", a) else "-digit first" if re.fullmatch(r"-\d", a) else "longer"] += 1
            if re.fullmatch(r"\d", a) and re.fullmatch(r"\d", b): c["one digit + one digit"] += 1
print(n, dict(c), full.most_common(5)); (R/"interp/out/circuit/tight_training.json").write_text(json.dumps(dict(n=n, first=c, setting=full.most_common(5)), indent=1))
