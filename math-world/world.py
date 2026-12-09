"""The counted shares for the drawn batch (world.json of the training picture's snapshot format).

For every scored position of the drawn batch (run.yaml), the shares of the next piece
counted over the whole training set, given the last 1, 2 and 3 pieces. Conditions never
reach across questions: before a question's first piece stands a "start" mark (id = menu
size), so for every piece b, adding up the 2-piece counts (x, b) over every x, start
included, gives the 1-piece count of b exactly. That is checked for every 1-piece
condition used. For answer pieces the true share is recorded too: all of it on the right
piece, because the maths decides it. The held-back questions are checked to never occur
in training, as whole questions.

  python world.py <run.yaml> <prepared data dir> <out world.json>
"""
import json, pathlib, sys, time

import numpy as np
import yaml

R4 = lambda v: float(f"{float(v):.4g}")
CHUNK = 200_000_000


def main(run_yaml, data, out):
    run = yaml.safe_load(pathlib.Path(run_yaml).read_text())
    V = len(run["menu"]); START = V; B = V + 1
    d = pathlib.Path(data) / "train"
    tok = np.memmap(d / "tokens.bin", dtype=np.uint16, mode="r")
    offsets = np.load(d / "offsets.npy")
    sep = np.load(d / "sep.npy")

    # the conditions needed
    wins = run["drawn_batch"]["windows"]
    posinfo = []  # (window, position, codes per level, next piece, part)
    for w, win in enumerate(wins):
        x, part, q = win["pieces"], win["part"], win["question"]
        for i in range(len(x) - 1):
            if part[i] == "-":
                continue
            codes = []
            for k in (1, 2, 3):
                c = 0
                for m in range(k):
                    j = i - m
                    s = x[j] if (j >= 0 and q[j] == q[i]) else START
                    c += s * B ** m
                    if s == START:  # everything further back is start too
                        for m2 in range(m + 1, k):
                            c += START * B ** m2
                        break
                codes.append(c)
            posinfo.append((w, i, codes, x[i + 1], part[i]))
    need1 = np.unique([p[2][0] for p in posinfo])
    need3 = np.unique([p[2][2] for p in posinfo])
    need2 = np.unique([p[2][1] for p in posinfo])

    counts = {1: {}, 2: {}, 3: {}}
    all2 = {}  # every (x, b) with b a needed 1-piece condition, x any piece or the start mark

    def add(store, keys):
        u, c = np.unique(keys, return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            store[k] = store.get(k, 0) + n

    t0 = time.time()
    N = len(tok)
    for s in range(0, N, CHUNK):
        e = min(N, s + CHUNK)
        lo = max(0, s - 2)
        ext = np.asarray(tok[lo:min(N, e + 1)]).astype(np.int64)
        lead, n = s - lo, e - s
        ext = np.concatenate([np.full(2 - lead, START), ext, np.zeros(e + 1 - min(N, e + 1), np.int64)])
        t, p1, p2, nxt = ext[2:2 + n], ext[1:1 + n], ext[0:n], ext[3:3 + n]
        j = np.arange(s, e)
        qi = np.searchsorted(offsets, j, side="right") - 1
        pos = j - offsets[qi]
        ok = (j + 1) != offsets[qi + 1]  # the last piece of a question has no next piece
        p1 = np.where(pos >= 1, p1, START)
        p2 = np.where(pos >= 2, p2, START)
        c1, c2, c3 = t, t + p1 * B, t + p1 * B + p2 * B * B
        m1 = ok & np.isin(c1, need1)
        add(counts[1], c1[m1] * V + nxt[m1])
        add(all2, c2[m1] * V + nxt[m1])
        m2 = ok & np.isin(c2, need2)
        add(counts[2], c2[m2] * V + nxt[m2])
        m3 = ok & np.isin(c3, need3)
        add(counts[3], c3[m3] * V + nxt[m3])
        print(f"{e / N:.0%} {time.time() - t0:.0f}s", flush=True)

    # check: fold the full 2-piece table over its first piece
    folded = {}
    for k, n in all2.items():
        code2, nx = divmod(k, V)
        b = code2 % B
        folded[b * V + nx] = folded.get(b * V + nx, 0) + n
    mismatch = sum(1 for k in set(folded) | set(counts[1]) if folded.get(k, 0) != counts[1].get(k, 0))

    # group counts by condition once (faster than scanning per position)
    by_cond = {L: {} for L in (1, 2, 3)}
    for L in (1, 2, 3):
        for k, n in counts[L].items():
            c, nx = divmod(k, V)
            by_cond[L].setdefault(c, {})[nx] = n

    positions = []
    for w, i, codes, nx, part in posinfo:
        rec = dict(window=w, position=i, part=part, next_piece=int(nx), levels={})
        for L, c in zip((1, 2, 3), codes):
            row = by_cond[L].get(c, {})
            n = sum(row.values())
            top = sorted(row.items(), key=lambda kv: -kv[1])[:16]
            rec["levels"][L] = [n, [int(k) for k, _ in top], [R4(v / n) for _, v in top], R4(1 - sum(v for _, v in top) / n) if n else 0]
        if part == "a":
            rec["true_share"] = [int(nx), 1.0]
        positions.append(rec)

    # held back: never in training as whole questions
    held = []
    for h in run["held_back"]:
        p = np.array(h["pieces"], np.uint16)
        L = len(p)
        cand = np.where(np.diff(offsets) == L)[0]
        found = 0
        for k0 in range(0, len(cand), 1_000_000):
            cc = cand[k0:k0 + 1_000_000]
            first = np.asarray(tok[offsets[cc]])
            cc = cc[first == p[0]]
            for qq in cc:
                if np.array_equal(np.asarray(tok[offsets[qq]:offsets[qq] + L]), p):
                    found += 1
        held.append(dict(index=h["index"], kind=h["kind"], times_in_training=found,
                         note="the whole question with its answer; at every answer position the counted condition is empty" if not found else "occurs in training"))

    world = dict(note="levels: for the last 1, 2 and 3 pieces before the scored piece (start mark = id %d before a question's first piece): "
                      "[times the condition occurred in training, top 16 next piece ids, their shares, share of all other pieces]. "
                      "true_share: answer pieces only, all on the right piece. True shares of question pieces wait on sg-c4d3ce." % START,
                 dataset="dat-ba8885 train-easy + train-medium + train-hard", start_mark=START, positions=positions, held_back=held,
                 check=dict(two_piece_folded_equals_one_piece=mismatch == 0, mismatched_entries=mismatch,
                            one_piece_conditions=int(len(need1))))
    pathlib.Path(out).write_text(json.dumps(world, separators=(",", ":")))
    print("check", world["check"], "held", [h["times_in_training"] for h in held], "size", pathlib.Path(out).stat().st_size)


if __name__ == "__main__":
    main(*sys.argv[1:4])
