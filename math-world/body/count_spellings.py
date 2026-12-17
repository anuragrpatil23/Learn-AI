"""How often the training questions write a sum each way (learn-ai experiment 6): both numbers whole, one or two digits first.
Reads the first N questions of each arithmetic kind and level; all other kinds are read too, since they hold sums as well."""
import collections, json, multiprocessing as mp, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
N = 60000
# the first number starts the sum: not preceded by a digit, point, sign, letter or bracket piece of a longer sum
SUM = re.compile(r"(?<![\w.)*/+-])(?<![-+*/] )(\d{1,2})( ?)([-+*/])( ?)(\d+)(?![\d.]| ?[-+*/(]|\w)")
def count(f):
    c = collections.Counter()
    with open(f) as h:
        for i, line in enumerate(h):
            if i >= 2 * N: break
            if i % 2 == 0:
                for a, l, op, r, b in SUM.findall(line):
                    c[f"{op} | {len(a)} | a{l}{'op'}{r}b"] += 1
    return f.parent.name, f.stem, c
if __name__ == "__main__":
    fs = sorted((ROOT / "data/mathematics_dataset-v1.0").glob("train-[emh]*/*.txt"))
    tot, where = collections.Counter(), collections.defaultdict(collections.Counter)
    with mp.Pool(6) as p:
        for lev, kind, c in p.imap_unordered(count, fs):
            tot.update(c)
            for k, n in c.items(): where[k][kind] += n
    out = {k: dict(n=tot[k], top=where[k].most_common(3)) for k in sorted(tot)}
    (ROOT / "body/out/spellings_in_training.json").write_text(json.dumps(dict(files=len(fs), questions_per_file=N, counts=out), indent=1))
    for k, v in out.items(): print(k, v["n"], v["top"])
