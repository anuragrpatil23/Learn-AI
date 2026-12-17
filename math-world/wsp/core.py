"""Shared pieces of the weight-space programming harness (learn-ai experiment 7, exp-53a2ea)."""
import hashlib, json, pathlib, sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "interp"))
import evaluate as Ev  # noqa: E402
import menu as Me      # noqa: E402

PRIVATE = HERE / "private"
START = ROOT / "data" / "runs" / "maths-30m" / "final.pt"
STORE = ROOT / "data" / "wsp"  # weights: candidates, the submission, the baselines (not in git)
END, SEP = 1, 2
PIECES, INDEX, WORDS = Me.load(ROOT / "menu.json")


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def start_state():
    s = torch.load(START, map_location="cpu", weights_only=False)
    return {k: v.float() for k, v in s["model"].items()}


def load_candidate(path):
    """A file from torch.save: a dict of tensors by name, whole model or only the replaced ones.
    Returns (full state dict, hash of the full weights, names given)."""
    given = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(given.get("model"), dict):
        given = given["model"]
    full = start_state()
    for k, v in given.items():
        if k not in full:
            raise SystemExit(f"No tensor called {k}. Names: {', '.join(list(full)[:9])} ...")
        if tuple(v.shape) != tuple(full[k].shape):
            raise SystemExit(f"{k} is {tuple(v.shape)}; the model needs {tuple(full[k].shape)}")
        if not torch.isfinite(v).all():
            raise SystemExit(f"{k} has values that are not finite")
        full[k] = v.detach().float().contiguous()
    return full, state_hash(full), list(given)


def state_hash(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_net(state, dev):
    net, _ = Ev.load(START, dev)
    net = net.float()
    net.load_state_dict(state)
    return net.eval()


def encode(text):
    return [INDEX[p] for p in Me.cut(text, "", WORDS)]


class Texts:
    """Questions as evaluate.greedy wants them, from [question, answer] pairs."""
    def __init__(self, pairs):
        q = [encode(a) for a, _ in pairs]
        self.rows = [np.array(x + [SEP] + encode(b) + [END]) for x, (_, b) in zip(q, pairs)]
        self.sep = np.array([len(x) for x in q])

    def question(self, i):
        return self.rows[i]


def answers(net, pairs, dev):
    """Greedy answers, scored as evaluate.py scores them: [(right, answer text)]"""
    got = Ev.greedy(net, Texts(pairs), np.arange(len(pairs)), dev, END, batch=512)
    return [(bool(ok), "".join(PIECES[i] for i in row if i != END)) for ok, _, row in got]


def accuracy(net, pairs, dev):
    return float(np.mean([a[0] for a in answers(net, pairs, dev)]))


def read(name):
    return json.loads((HERE / name).read_text())


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
