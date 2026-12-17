"""Where problems come from, and how hard they are (learn-ai experiment 4).

Every source has the generator's call, agreed with w-learn-ai-bceb77-gen:
  generate(kind, level, n, seed) -> [{"question", "answer", "kind"}, ...]
Two sources: the fixed generator in ../rl_env, and a stand-in that samples DeepMind's released training files,
with train-easy, train-medium and train-hard as levels 1 to 3.
"""
import concurrent.futures as cf
import importlib, json, multiprocessing as mp, pathlib, sys, traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import menu as Me  # noqa: E402

RAW = ROOT / "data" / "mathematics_dataset-v1.0"
END, SEP = 1, 2


# Never trained on, nor their _composed, _more, _longer or _big forms (named by w-learn-ai-bceb77-gen, 2026-12-17).
HELD_OUT = ("comparison__kth_biggest", "comparison__closest", "arithmetic__mixed", "numbers__round_number",
            "algebra__polynomial_roots")


def is_held_out(kind, names):
    return any(kind == h or kind.startswith(h + "_") for h in names)


class Cutter:
    """Text to piece ids with the frozen menu. None when a character is not on the menu."""
    def __init__(self, path=ROOT / "menu.json"):
        self.pieces, self.index, self.words = Me.load(path)

    def ids(self, text, kind):
        try:
            return [self.index[p] for p in Me.cut(text, kind, self.words)]
        except KeyError:
            return None

    def problem(self, d):
        q, a = self.ids(d["question"], d["kind"]), self.ids(d["answer"], d["kind"])
        if q is None or a is None:
            return None
        return dict(d, prompt=q + [SEP], gold=a + [END])


def read_pairs(path):
    lines = pathlib.Path(path).read_text().splitlines()
    return list(zip(lines[0::2], lines[1::2]))


def read_set(name, raw=RAW):
    """A test set as dicts: 'interpolate' or 'extrapolate' (DeepMind's files), or a jsonl of question, answer, kind."""
    if name in ("interpolate", "extrapolate"):
        files = sorted((pathlib.Path(raw) / name).glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"no files in {pathlib.Path(raw) / name}")
        return [dict(question=q, answer=a, kind=f.stem) for f in files for q, a in read_pairs(f)]
    return [json.loads(l) for l in pathlib.Path(name).read_text().splitlines() if l.strip()]


class StandIn:
    """DeepMind's training files, until the generator is ready."""
    LEVELS = ("train-easy", "train-medium", "train-hard")

    def __init__(self, raw=RAW):
        self.raw, self.files = pathlib.Path(raw), {}

    def top(self, kind):
        return len(self.LEVELS)

    def held_out(self):
        return set(HELD_OUT)

    def generate(self, kind, level, n, seed):
        key = (kind, level)
        if key not in self.files:
            self.files[key] = read_pairs(self.raw / self.LEVELS[level - 1] / f"{kind}.txt")
        rows = self.files[key]
        pick = np.random.default_rng(seed).integers(0, len(rows), n)
        return [dict(question=rows[i][0], answer=rows[i][1], kind=kind) for i in pick]


class Generator:
    """The fixed generator (../rl_env/zone.py). It keeps its own worker processes, so it is called straight from Feed's thread."""
    def __init__(self, module="zone"):
        sys.path.insert(0, str(ROOT / "rl_env"))
        self.m = importlib.import_module(module)

    def top(self, kind):
        return self.m.LEVELS[kind]

    def held_out(self):
        return set(self.m.HELD_OUT_KINDS)

    def generate(self, kind, level, n, seed):
        return self.m.generate(kind, level, n, seed)


class Levels:
    """Each kind's level, moved so that the model is right about 30 to 70% of the time.

    A rate is counted only over problems asked at the present level, and a move waits for `need` of them. Between two
    levels that fall either side of the band the level goes back and forth, which mixes the two."""
    def __init__(self, kinds, top, start=1, low=0.3, high=0.7, need=256, hold=False):
        self.level = {k: min(start, top(k)) for k in kinds}
        self.top = {k: top(k) for k in kinds}
        self.low, self.high, self.need, self.hold = low, high, need, hold
        self.right, self.seen = {k: 0.0 for k in kinds}, {k: 0 for k in kinds}

    def update(self, kind, level, rates):
        """rates: the share of attempts right, one per problem of this kind asked at `level`."""
        if level != self.level[kind]:
            return  # made before the last move
        self.right[kind] += float(np.sum(rates))
        self.seen[kind] += len(rates)
        if self.seen[kind] < self.need:
            return
        r = self.right[kind] / self.seen[kind]
        if not self.hold:
            if r > self.high:
                self.level[kind] = min(self.top[kind], level + 1)
            elif r < self.low:
                self.level[kind] = max(1, level - 1)
        self.right[kind], self.seen[kind] = 0.0, 0

    def state(self):
        return dict(level=self.level, right=self.right, seen=self.seen)

    def load(self, s):
        self.level, self.right, self.seen = s["level"], s["right"], s["seen"]


def split(kinds, n, shares=None):
    """Problems per kind in a step. Kinds named in `shares` get that share of n; the others divide the rest evenly.
    With no shares, every kind gets the same number, rounded up."""
    shares = shares or {}
    if set(shares) - set(kinds):
        raise SystemExit(f"shares given for kinds that are not trained on: {sorted(set(shares) - set(kinds))}")
    if not shares:
        return {k: -(-n // len(kinds)) for k in kinds}
    rest = [k for k in kinds if k not in shares]
    left = 1 - sum(shares.values())
    if min(shares.values()) <= 0 or left < -1e-9 or (left > 1e-9) != bool(rest):
        raise SystemExit(f"shares must be above 0 and, with the kinds not named, come to 1: {shares}")
    return {k: max(1, round(n * (shares[k] if k in shares else left / len(rest)))) for k in kinds}


class Feed:
    """Batches of problems, made one batch ahead while the GPU works. Nothing in `exclude` (test questions) is let
    through, and a held-out kind stops the run at the start."""
    def __init__(self, source, levels, kinds, n, seed, exclude=(), held_out=(), shares=None):
        names = source.held_out() | set(HELD_OUT) | set(held_out)
        bad = [k for k in kinds if is_held_out(k, names)]
        if bad:
            raise SystemExit(f"held-out kinds must not be trained on: {bad}")
        self.source, self.levels, self.kinds, self.seed = source, levels, kinds, seed
        self.count = split(kinds, n, shares)
        self.exclude, self.cut = set(exclude), Cutter()
        self.dropped = 0  # problems refused because they are in a test set or have a character not on the menu
        self.failed = 0  # requests the generator could not finish
        self.thread = cf.ThreadPoolExecutor(1)
        self.next = None

    def _make(self, step, level):
        out = []
        for j, k in enumerate(self.kinds):
            got, tries, per = [], 0, self.count[k]
            while len(got) < per:
                tries += 1
                if tries > 20:
                    raise RuntimeError(f"{k} level {level[k]}: 20 tries did not make {per} usable problems")
                # a seed of its own for every (run, step, kind, try), so no batch repeats another
                seed = int(np.random.SeedSequence([self.seed, step, j, tries]).generate_state(1)[0])
                try:
                    made = self.source.generate(k, level[k], per - len(got), seed)
                except RuntimeError as e:  # a rare problem the generator can't finish: ask again with the next seed
                    self.failed += 1
                    print(f"generator failed at step {step}, {k} level {level[k]}, seed {seed}: {e}", file=sys.stderr, flush=True)
                    continue
                for d in made:
                    p = None if d["question"] in self.exclude else self.cut.problem(d)
                    if p is None:
                        self.dropped += 1
                    else:
                        got.append(dict(p, level=level[k]))
            out += got
        return out

    def start(self, step):
        self.next = self.thread.submit(self._make, step, dict(self.levels.level))

    def get(self, step):
        """This step's problems; the next step's are started at once, at the levels known now."""
        if self.next is None:
            self.start(step)
        out = self.next.result()
        self.start(step + 1)
        return out


def _serve(line, make):
    """The other process: makes each batch it is asked for, until the trainer is gone."""
    try:
        feed = make()
        while True:
            step, level = line.recv()
            line.send((feed._make(step, level), dict(dropped=feed.dropped, failed=feed.failed, excluded=len(feed.exclude)), None))
    except (EOFError, BrokenPipeError):
        pass  # the trainer has ended
    except BaseException:
        line.send((None, {}, traceback.format_exc()))


class Apart:
    """Feed in a process of its own, so that making problems takes nothing from the program that launches the GPU's work.
    On an H100 sampling took 1.65 s alone and 2.7 s in training, beside Feed's thread (2026-12-17). `make` builds the Feed there (a picklable call)."""
    def __init__(self, make, levels):
        ctx = mp.get_context("spawn")
        self.line, other = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(other, make), daemon=True)
        self.process.start()
        other.close()  # so that each side sees the other end
        self.levels, self.asked, self.dropped, self.failed, self.excluded = levels, None, 0, 0, None

    def start(self, step):
        self.line.send((step, dict(self.levels.level)))
        self.asked = step

    def _take(self):
        try:
            out, count, error = self.line.recv()
        except EOFError:
            raise RuntimeError("the process making problems ended") from None
        if error:
            raise RuntimeError("the process making problems failed:\n" + error)
        return out, count

    def get(self, step):
        """This step's problems; the next step's are started at once, at the levels known now."""
        if self.asked != step:
            if self.asked is not None:
                self._take()  # a batch for another step, not wanted
            self.start(step)
        out, count = self._take()
        self.dropped, self.failed, self.excluded = count["dropped"], count["failed"], count["excluded"]
        self.start(step + 1)
        return out
