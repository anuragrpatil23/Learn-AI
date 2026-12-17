"""Is the generator right? Run with .venv/bin/python, one check per call so they can go side by side.
  released <kind> <split file>   recompute DeepMind's released answers: is recompute.py itself right?
  same <kind>                    DeepMind's own code and settings against the released files: same shape of question?
  probability                    our formula against DeepMind's own probability code
"""
import collections, random, re, sys
import gen_problems as P
import recompute as R

D = str(P.__file__).rsplit("/", 2)[0] + "/data/mathematics_dataset-v1.0/"


def released(split, kind, n):
    with open(D + split + "/" + kind + ".txt") as f:
        return [(f.readline().rstrip("\n"), f.readline().rstrip("\n")) for _ in range(n)]


def shape(q):
    q = re.sub(r"(?<=from )[a-z]+|(?<=sequence )[a-z]+", "L", q)
    return re.sub(r"\b[a-z]\b", "x", re.sub(r"\d+", "9", q))


def report(name, pairs, kind):
    bad = []
    for q, a in pairs:
        try:
            ok = R.right(kind, q, a)
        except Exception as e:
            ok = False
            a = a + "   [" + repr(e)[:80] + "]"
        if not ok:
            bad.append((q, a))
    print(name, kind, "recomputed", len(pairs), "wrong", len(bad), bad[:3], flush=True)


what = sys.argv[1]
if what == "released":
    split, kind = sys.argv[2:4]
    report("released " + split, released(split, kind, 300 if "roots" in kind else 5000), kind)
elif what == "same":
    split, kind = sys.argv[2:4]
    P.seed_all("same", kind)
    f = P.deepmind(split)[kind]
    n = 150 if "prob" in kind or "roots" in kind or "sort_more" in kind else 2000
    if "more_samples" in kind or "sort_more" in kind:
        n = 30  # these run at 4 to 10 a second
    ours, theirs = [P.sample(f) for _ in range(n)], released(split, kind, 10000)
    report("generated " + split, ours, kind)
    first = lambda d: collections.Counter(" ".join(re.findall(r"[A-Za-z]{2,}", q)[:3]) if "prob" not in kind
                                          else re.sub(r"\W+", " ", shape(q))[:12] for q, _ in d)
    a, b = first(ours), first(theirs)
    print("   words: not in released", [w for w in a if w not in b][:5], "| missing here", [w for w, c in b.items() if w not in a and c > 5 * len(theirs) / n][:5])
    ln = lambda d, i: "%.1f" % (sum(len(x[i]) for x in d) / len(d))
    print("   mean length, question and answer: ours", ln(ours, 0), ln(ours, 1), "released", ln(theirs, 0), ln(theirs, 1), flush=True)
elif what == "probability":
    from mathematics_dataset.modules import probability as prob
    for which, f in (("sequence", prob.swr_prob_sequence), ("level_set", prob.swr_prob_level_set)):
        P.seed_all("prob", which)
        pairs = [P.sample(lambda: f(True, [2, 4])) for _ in range(400)]
        report("DeepMind's own code", pairs, "probability__" + which)
        # and the shape of ours at DeepMind's settings
        ours = [P.sample(lambda: P._probability(which, True, random.randint(2, 4), 20)) for _ in range(20000)]
        theirs = released("train-easy", "probability__swr_p_" + which, 20000)
        for name, d in (("ours", ours), ("released", theirs)):
            print("  ", which, name, "mean question %.1f answer %.2f, share answered 0 %.3f, 1 %.3f" % (
                sum(len(q) for q, _ in d) / len(d), sum(len(a) for _, a in d) / len(d),
                sum(a == "0" for _, a in d) / len(d), sum(a == "1" for _, a in d) / len(d)))
        report("ours", ours, "probability__" + which)
