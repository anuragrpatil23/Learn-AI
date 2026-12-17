"""Ask one body every question in questions.json, greedily, and keep its replies (learn-ai experiment 6).

  python ask.py --body qwen-0.6b --sets interpolate,extrapolate [--part 0/2]
  python ask.py --body maths-30m

Replies go to out/<body>/<set>.<shots>.json, one file per prompt, so a stopped run carries on where it was.
A reply is right only if its text up to the newline (Qwen) or <end> (ours) is the answer exactly. Run in float32,
as evaluate.py does, because bfloat16 flips near-ties.
"""
import argparse, collections, json, pathlib, sys, time

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
STOP = 100  # the safety stop of evaluate.py; a reply that reaches it is counted and wrong


class Ours:
    def __init__(self, name, dev):
        sys.path.insert(0, str(ROOT))
        import menu
        from evaluate import load
        self.menu, self.dev = menu, dev
        self.net, _ = load(ROOT / "data/runs" / name / "final.pt", dev)
        self.pieces, self.index, self.words = menu.load(ROOT / "menu.json")

    @torch.no_grad()
    def replies(self, shots, qs, kind, batch=100):
        """Shots are unused: these models were trained on single questions. Questions are padded on the left and the
        padding masked. Positions are relative (rotary), so the padding doesn't move anything."""
        ids = [[self.index[p] for p in self.menu.cut(q, kind, self.words)] + [2] for q in qs]
        out, order = [None] * len(qs), sorted(range(len(qs)), key=lambda j: len(ids[j]))
        for c in range(0, len(order), batch):
            js = order[c:c + batch]
            W = max(len(ids[j]) for j in js)
            pad = torch.tensor([W - len(ids[j]) for j in js], device=self.dev)
            x = torch.tensor([[0] * (W - len(ids[j])) + ids[j] for j in js], device=self.dev)
            real = torch.arange(W + STOP, device=self.dev)[None] >= pad[:, None]
            causal = torch.ones(W, W, dtype=torch.bool, device=self.dev).tril()
            # a padding place may look at itself, so that its softmax is not over nothing
            first = (causal & real[:, None, :W]) | torch.eye(W, dtype=torch.bool, device=self.dev)
            cache = [dict() for _ in self.net.blocks]
            nxt = self.net(x, first[:, None], cache=cache, start=0)[:, -1].argmax(-1)
            gen, done = [nxt], nxt == 1
            while not done.all() and len(gen) < STOP:
                n = W + len(gen)
                nxt = self.net(nxt[:, None], real[:, None, None, :n], cache=cache, start=n - 1)[:, -1].argmax(-1)
                gen.append(nxt)
                done |= nxt == 1
            for j, row in zip(js, torch.stack(gen, 1).tolist()):
                ended = 1 in row
                out[j] = ("".join(self.pieces[i] for i in (row[:row.index(1)] if ended else row)), ended)
        return out


class Qwen:
    def __init__(self, name, dev, dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = f"Qwen/Qwen3-{name.split('-')[1].upper()}-Base"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
        self.dev = dev
        self.ends = torch.tensor([i for i in range(len(self.tok)) if "\n" in self.tok.decode([i])] +
                                 [self.tok.convert_tokens_to_ids("<|endoftext|>")], device=dev)

    @torch.no_grad()
    def replies(self, shots, qs, kind, pieces=50000):
        """The shots are read once and their cache shared. Questions are padded on the left, after the shots; padding is
        masked and takes no position, so each question is read as if alone after the shots.
        A batch is at most 200 questions and about `pieces` pieces, the shots and 30 reply pieces included."""
        tok, net, dev = self.tok, self.net, self.dev
        pre = tok(shots).input_ids
        ids = [tok(q + "\n").input_ids for q in qs]
        for q, x in zip(qs, ids):
            assert tok(shots + q + "\n").input_ids == pre + x, q
        order = sorted(range(len(qs)), key=lambda j: len(ids[j]))
        out = [None] * len(qs)
        while order:  # longest questions first
            W, P = len(ids[order[-1]]), len(pre)
            B = min(200, len(order), max(1, pieces // (P + W + 30)))
            js, order = order[-B:], order[:-B]
            cache = net(torch.tensor([pre], device=dev), use_cache=True, logits_to_keep=1).past_key_values
            cache.batch_repeat_interleave(B)
            x = torch.tensor([[pre[0]] * (W - len(ids[j])) + ids[j] for j in js], device=dev)
            real = torch.tensor([[0] * (W - len(ids[j])) + [1] * len(ids[j]) for j in js], device=dev)
            mask = torch.cat([torch.ones(B, P, dtype=torch.long, device=dev), real], 1)
            pos = (P + real.cumsum(1) - 1).clamp(min=0)
            gen, done = [], torch.zeros(B, dtype=torch.bool, device=dev)
            while True:
                r = net(x, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
                x = r.logits[:, -1].argmax(-1)[:, None]
                gen.append(x)
                done |= torch.isin(x[:, 0], self.ends)
                if done.all() or len(gen) == STOP:
                    break
                mask = torch.cat([mask, mask.new_ones(B, 1)], 1)
                pos = pos[:, -1:] + 1
            ends = set(self.ends.tolist())
            for j, row in zip(js, torch.cat(gen, 1).tolist()):
                stop = next((i for i, t in enumerate(row) if t in ends), None)
                text = tok.decode(row if stop is None else row[:stop + 1])
                out[j] = (text.split("\n")[0].replace("<|endoftext|>", ""), stop is not None)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--sets", default="interpolate,extrapolate,spacing,digits,length,app")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="prompts to do, for a speed test")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    data = json.loads((HERE / "questions.json").read_text())
    ours = a.body.startswith("maths")
    groups = collections.defaultdict(list)
    for q in data["questions"]:
        if q["set"] in a.sets.split(",") and not (ours and q.get("style", "words") != "words"):
            groups[q["set"], q["shots"], q["kind"]].append(q)
    i, n = map(int, a.part.split("/"))
    todo = list(groups.items())[i::n]
    out = pathlib.Path(a.out) / a.body
    out.mkdir(parents=True, exist_ok=True)
    todo = [(k, g) for k, g in todo if not (out / f"{name(k)}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    dev = "cuda" if torch.cuda.is_available() else "mps"
    body = Ours(a.body, dev) if ours else Qwen(a.body, dev, getattr(torch, a.dtype))
    for k, g in todo:
        t = time.time()
        r = body.replies(data["shots"][k[1]], [q["q"] for q in g], k[2])
        rows = [dict(id=q["id"], reply=x, ended=e, right=e and x == q["a"]) for q, (x, e) in zip(g, r)]
        (out / f"{name(k)}.json").write_text(json.dumps(rows))
        print(f"{a.body} {name(k)} {sum(x['right'] for x in rows) / len(rows):.3f} of {len(rows)}, {time.time() - t:.1f} s", flush=True)


def name(k):
    signs = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
    return ".".join([k[0], "".join(signs.get(c, c) for c in k[1]).replace(" ", "_")] + ([k[2]] if k[2] not in signs else []))


if __name__ == "__main__":
    main()
