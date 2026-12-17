"""What the next model practises on (learn-ai experiment 8): the training text, mixed by kind and difficulty,
plus pools of new questions (pools.py).

A cell is one kind at one difficulty ("numbers__is_prime|hard"), or one pool ("pool:tight_sums"). Each cell is read in
its own fresh shuffle, again and again, and remembers where it is, so the mix can change at any step without any
question being read twice before the rest of its cell. With no instructions every cell gets its natural share, which is
the even shuffle of experiment 3. The held-out probes are taken out of the training text and never practised.
"""
import json, pathlib, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402

DIFFS = ["easy", "medium", "hard"]
PROBE_SEED = 20261217
PER_KIND = 250


class Row:
    """A few questions side by side, in the shape train.pack reads."""
    def __init__(self, mx, ids):
        self.q = [mx.question(i) for i in ids]
        self.offsets = np.concatenate([[0], np.cumsum([len(t) for t in self.q])])
        self.sep, self.kind, self.area_of_kind = mx.sep_of(ids), mx.kind_of(ids), mx.area_of_kind

    def question(self, i):
        return self.q[i]


class Cells:
    """The cells, their sizes, the pools and the shares: all that training needs to know. The text itself is in Mix,
    which lives in the process that makes the batches (feed.py)."""
    def __init__(self, kinds, area_of_kind, cells, sizes, n_base):
        self.kinds, self.area_of_kind, self.cells, self.sizes = kinds, area_of_kind, list(cells), list(sizes)
        self.n_base = self.n = n_base
        self.pools = {}  # name: (first id, tokens, offsets, sep, kind number, probe ids)

    def add_pool(self, path):
        """A file from pools.py. Its first 250 questions are its probes and are never practised."""
        z = np.load(path, allow_pickle=False)
        name, n, at = str(z["name"]), len(z["sep"]), self.n
        if f"pool:{name}" in self.cells:
            return
        self.pools = {**self.pools, name: (at, z["tokens"], z["offsets"], z["sep"], self.kinds.index(str(z["kind"])),
                                           np.arange(at, at + PER_KIND, dtype=np.int64))}
        self.n += n
        self.sizes.append(n - PER_KIND)
        self.cells.append(f"pool:{name}")

    def _pool(self, i):
        return next(p for p in self.pools.values() if p[0] <= i < p[0] + len(p[3]))

    def question(self, i):
        at, tokens, offsets, *_ = self._pool(i)
        return tokens[offsets[i - at]:offsets[i - at + 1]]

    def sep_of(self, ids):
        return np.array([p[3][i - p[0]] for i in ids for p in [self._pool(i)]], np.int64)

    def kind_of(self, ids):
        return np.array([self._pool(i)[4] for i in ids], np.int64)

    def shares(self, mix):
        """mix: {"kind" or "kind|difficulty" or "pool:name": number}. For training text the number multiplies the
        natural share. For a pool it is the pool's share of all questions (0.02 is 2 in 100)."""
        known = set(self.cells) | set(self.kinds)
        wrong = [k for k in mix if k not in known]
        if wrong:
            raise ValueError(f"not a kind, a cell or a loaded pool: {wrong}")
        if any(not np.isfinite(v) or v < 0 for v in mix.values()):
            raise ValueError("shares must be zero or more")
        natural = np.array([0 if c.startswith("pool:") else n for c, n in zip(self.cells, self.sizes)], float)
        w = natural / natural.sum()
        pool = np.zeros(len(w))
        for i, c in enumerate(self.cells):
            if c.startswith("pool:"):
                pool[i] = mix.get(c, 0)
            else:
                w[i] *= mix.get(c.split("|")[0], 1) * mix.get(c, 1)
        if pool.sum() > 0.5 or w.sum() <= 0:
            raise ValueError("pools may be at most half of what is read, and the training text cannot be all zero")
        return w / w.sum() * (1 - pool.sum()) + pool


class Mix(Cells):
    """The training text in cells, and the batches drawn from it."""
    def __init__(self, data, ram=True):
        base = T.Split(pathlib.Path(data) / "train", ram=ram)
        self.base = base
        diff = np.load(pathlib.Path(data) / "train" / "diff.npy")
        cell = base.kind.astype(np.uint8) * 3 + diff
        by_cell = np.argsort(cell, kind="stable").astype(np.uint32)
        count = np.bincount(cell, minlength=3 * len(base.kinds))
        ends = np.cumsum(count)
        cells, self.members, probes = [], [], []
        r = np.random.default_rng(PROBE_SEED)
        for k, kind in enumerate(base.kinds):
            for d, name in enumerate(DIFFS):
                c = 3 * k + d
                rows = by_cell[ends[c] - count[c]:ends[c]]
                want = PER_KIND // 3 + (d < PER_KIND % 3)
                out = np.zeros(len(rows), bool)
                out[r.choice(len(rows), want, replace=False)] = True
                probes.append(rows[out])
                cells.append(f"{kind}|{name}")
                self.members.append(rows[~out])
        self.probes = np.concatenate(probes).astype(np.int64)
        super().__init__(list(base.kinds), base.area_of_kind, cells, map(len, self.members), base.n)
        self.now = self.shares({})

    def add_pool(self, path):
        at, known = self.n, len(self.cells)
        super().add_pool(path)
        if len(self.cells) > known:
            self.members.append(np.arange(at + PER_KIND, self.n, dtype=np.uint32))

    def question(self, i):
        i = int(i)
        return self.base.question(i) if i < self.n_base else super().question(i)

    def _look(self, ids, array, from_pool):
        ids = np.asarray(ids, np.int64)
        out = np.empty(len(ids), np.int64)
        old = ids < self.n_base
        out[old] = array[ids[old]]
        if not old.all():
            out[~old] = from_pool(ids[~old])
        return out

    def sep_of(self, ids):
        return self._look(ids, self.base.sep, super().sep_of)

    def kind_of(self, ids):
        return self._look(ids, self.base.kind, super().kind_of)

    def batches(self, state, batch, seed):
        """Yields (batch, state after it), drawn by self.now, which may be replaced between batches. state holds each cell's place by name, so pools can come and go."""
        places = {c: list(v) for c, v in state.get("places", {}).items()}
        drawn, waiting, order = state.get("drawn", 0), np.zeros(0, np.int64), {}

        def take(c, m):
            name, rows = self.cells[c], self.members[c]
            got = []
            while m:
                turn, at = places.setdefault(name, [0, 0])
                if c not in order:
                    order[c] = np.random.default_rng([seed, turn, *name.encode()]).permutation(rows)
                part = order[c][at:at + m]
                got.append(part)
                m -= len(part)
                places[name] = [turn, at + len(part)]
                if at + len(part) >= len(rows):
                    places[name] = [turn + 1, 0]
                    del order[c]
            return np.concatenate(got)

        need = batch * 20  # pack's look-ahead
        while True:
            m = need - len(waiting)
            r, shares = np.random.default_rng([seed, 7, drawn]), self.now
            cells, counts = np.unique(r.choice(len(shares), m, p=shares), return_counts=True)
            new = np.concatenate([take(c, int(k)) for c, k in zip(cells, counts)]).astype(np.int64)
            r.shuffle(new)
            row = np.concatenate([waiting, new])
            view = Row(self, row)
            b, used = T.pack(view, np.arange(len(row)), 0, batch)
            b["kinds"] = np.bincount(view.kind[:used], minlength=len(self.kinds))
            b["kind_at"] = kinds_at(b, view.kind)
            b["from_pools"] = int((row[:used] >= self.n_base).sum())
            waiting, drawn = row[used:], drawn + 1
            # the few questions drawn but not yet read are dropped when a job ends: about 1,400
            yield b, dict(places={k: list(v) for k, v in places.items()}, drawn=drawn)


def kinds_at(b, kind):
    """The kind of the question each piece of the batch belongs to (-1 in the padding)."""
    doc, real = b["doc"], b["doc"] < 1000
    count = np.where(real, doc, 0).max(1)
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    return np.where(real, kind[np.where(real, first[:, None] + doc - 1, 0)], -1)


if __name__ == "__main__":  # a check on this machine: python tend/mix.py data/prepared
    import time
    t = time.time()
    m = Mix(sys.argv[1], ram=False)
    print(f"cells laid out in {time.time() - t:.1f} s; {len(m.probes)} probes; {m.n:,} questions")
    m.now = s = m.shares({"numbers__is_prime": 3, "algebra__linear_1d|hard": 0})
    g, seen, t = m.batches({}, 128, 1), np.zeros(len(m.kinds)), time.time()
    for i in range(60):
        b, st = next(g)
        seen += b["kinds"]
    print(f"{(time.time() - t) / 60 * 1000:.1f} ms a batch, the first passes' shuffles included")
    want = np.array([s[[i for i, c in enumerate(m.cells) if c.split('|')[0] == k]].sum() for k in m.kinds])
    print("largest gap between asked and read share of a kind:", float(np.abs(seen / seen.sum() - want).max()))
    full = np.zeros(m.n, bool)
    for x in m.members:
        full[x] = True
    assert not full[m.probes].any() and full.sum() == m.n - len(m.probes)
    print("probes are out of the practice text; every other question is in it once")
