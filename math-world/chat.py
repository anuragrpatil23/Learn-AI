"""Ask a trained maths model questions in the terminal (learn-ai experiment 3).

The model has only seen "question, then answer", so whatever you type is read as a maths
question. It answers greedily, piece by piece, until <end>, as evaluate.py scores it. Beside
each answer piece it shows its top choices and their shares, so you can see how sure it was
and what it nearly wrote.

  ../model-diagrams/.venv/bin/python chat.py                  # the 30M model
  ../model-diagrams/.venv/bin/python chat.py --size 10m       # any folder data/runs/maths-<size>/ with final.pt
  ../model-diagrams/.venv/bin/python chat.py --kind probability__swr_p_sequence   # cut a probability question's letter bag

(math-world/.venv has no PyTorch; model-diagrams/.venv has it.)
Runs on the laptop (Apple GPU if there is one), never on Minerva: a chat leaves a GPU idle.
Commands at the prompt: :size <name> to switch model, :top <n> for more choices, :q to quit.
"""
import argparse, json, pathlib, readline  # noqa: F401  (readline gives line editing and history)

import torch

import menu as Me
from evaluate import load

HERE = pathlib.Path(__file__).parent
STOP = 100  # same safety stop as evaluate.py


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Model:
    def __init__(self, size, dev):
        path = HERE / "data" / "runs" / f"maths-{size}" / "final.pt"
        if not path.exists():
            have = sorted(p.parent.name for p in (HERE / "data" / "runs").glob("*/final.pt"))
            raise SystemExit(f"No {path}. On this laptop: {', '.join(have)}")
        self.net, _ = load(path, dev)
        self.size, self.dev = size, dev

    @torch.no_grad()
    def answer(self, ids, top):
        """Greedy answer: a list of (piece id, [(id, share), ...]) per step, ending at <end>."""
        seq = torch.tensor([ids], device=self.dev)
        steps = []
        for _ in range(STOP):
            shares = self.net(seq)[0, -1].float().softmax(-1)
            best = shares.topk(top)
            choice = [(int(i), float(s)) for s, i in zip(best.values, best.indices)]
            steps.append((choice[0][0], choice))
            if choice[0][0] == END:
                break
            seq = torch.cat([seq, best.indices[:1].view(1, 1)], 1)
        return steps


def show(piece):
    return {" ": "␣", "<end>": "<end>"}.get(piece, piece)


def main():
    global END
    a = argparse.ArgumentParser()
    a.add_argument("--size", default="30m")
    a.add_argument("--kind", default="", help="the dataset kind, only for its cutting rule")
    a.add_argument("--top", type=int, default=3)
    a = a.parse_args()

    m = json.loads((HERE / "menu.json").read_text())
    pieces, words = m["pieces"], set(m["words"])
    index = {p: i for i, p in enumerate(pieces)}
    END, SEP = index["<end>"], index["<sep>"]
    dev = device()
    model, top = Model(a.size, dev), a.top
    print(f"maths-{a.size} on {dev}. Type a question; :size <name>, :top <n>, :q to quit.")

    while True:
        try:
            q = input(f"\n[{model.size}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in (":q", ":quit"):
            break
        if q.startswith(":size "):
            try:
                model = Model(q.split()[1], dev)
                print(f"now maths-{model.size}")
            except SystemExit as e:
                print(e)
            continue
        if q.startswith(":top "):
            top = max(1, int(q.split()[1]))
            continue

        cut = Me.cut(q, a.kind, words)
        unknown = [p for p in cut if p not in index]
        if unknown:
            print(f"Not on the menu, can't be read: {unknown}")
            continue
        spelled = [w for w in Me.runs(q, a.kind) if w[1] and w[0] not in words]
        if spelled:
            print("Spelled out letter by letter (not menu words): " + ", ".join(w[0] for w in spelled))

        steps = model.answer([index[p] for p in cut] + [SEP], top)
        text = "".join(pieces[i] for i, _ in steps if i != END)
        ended = steps[-1][0] == END
        print(f"answer: {text}" + ("" if ended else f"   (no <end> within {STOP} pieces)"))
        for i, choice in steps:
            alts = "   ".join(f"{show(pieces[j])} {s:.0%}" for j, s in choice)
            print(f"   {show(pieces[i]):>6} | {alts}")


if __name__ == "__main__":
    main()
