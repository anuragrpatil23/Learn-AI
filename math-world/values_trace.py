"""Real numbers from inside the model for the training picture: the model-diagram values format (as GPT-2 has it),
one file per drawn question per step whose weights exist.

    python values_trace.py <run out dir>

Writes <out>/picture/values/index.json, values/<step>/weights.json and values/<step>/q<i>.json, where i is the
question's index in run.yaml drawn_batch.questions. Steps: every picture_raw/<step>.weights.npz if the run saved
weight snapshots, otherwise final.pt alone, labelled with the step it was saved at.

A question is traced alone, from its first piece to its end mark. That gives the same numbers as tracing it in its
window: each piece looks back only at its own question, and turning by place (rotary) depends only on the distance
between two pieces. The script checks this on one window per step.

The format keeps at most 32 rows. A question with more pieces keeps 32, named by row_ids: any of the 12 chosen
positions that fall in it, then its last pieces (all its answer pieces and the end of the question); attention maps keep the same positions as rows and as columns (col_ids).
Inside the blocks, the numbers are block 0's, as on the GPT-2 page.
"""
import hashlib, json, math, pathlib, sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import model as Mo
import formats as Fm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "model-diagrams"))
from modeldiagram.values import r4, drawn, keep, corner, row_lengths   # noqa: E402

N, TOP = 32, 8


def word(pieces, i):
    s = pieces[i]
    return s.replace("\n", "\\n").strip() or repr(s)


def trace(net, ids):
    """One pass over one question, block 0's tensors kept whole, every tensor named as in the model file."""
    c = net.c
    T = ids.shape[1]
    H, hd = c.n_head, c.d // c.n_head
    cos, sin = Mo.rotary(T, hd, ids.device)
    d = {"ids": ids.float()}
    x = net.embed(ids)
    d["embed.out"] = x
    for i, b in enumerate(net.blocks):
        keepit = i == 0
        h = b.n1(x)
        q, k, v = b.attn.qkv(h).view(1, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = Mo.apply_rotary(q, cos, sin), Mo.apply_rotary(k, cos, sin)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        w = sc.softmax(-1)
        mixed = (w @ v).transpose(1, 2).reshape(1, T, c.d)
        ao = b.attn.out(mixed)
        a1 = x + ao
        h2 = b.n2(a1)
        pre = b.up(h2)
        act = F.gelu(pre)
        mo = b.down(act)
        x = a1 + mo
        if keepit:
            flat = lambda t: t.transpose(1, 2).reshape(1, T, c.d)
            d.update({"norm1.out": h, "attn.q": flat(q), "attn.k": flat(k), "attn.v": flat(v), "attn.scores": sc,
                      "attn.weights": w, "attn.mixed": mixed, "attn.out": ao, "add1.out": a1, "norm2.out": h2,
                      "mlp.pre": pre, "mlp.act": act, "mlp.out": mo, "add2.out": x})
    d["after_blocks"] = x
    d["norm.out"] = net.norm(x)
    d["unembed.out"] = d["norm.out"] @ net.embed.weight.T
    d["output.out"] = d["unembed.out"].softmax(-1)
    return d


def block0_weights(net):
    b, D = net.blocks[0], net.c.d
    qkv = b.attn.qkv.weight
    return {"embed.weight": net.embed.weight, "norm1.weight": b.n1.weight, "norm1.bias": b.n1.bias,
            "norm2.weight": b.n2.weight, "norm2.bias": b.n2.bias,
            "attn.q.weight": qkv[:D], "attn.k.weight": qkv[D:2 * D], "attn.v.weight": qkv[2 * D:],
            "attn.out.weight": b.attn.out.weight, "mlp.up.weight": b.up.weight, "mlp.down.weight": b.down.weight,
            "norm.weight": net.norm.weight, "norm.bias": net.norm.bias}


def at(t, rows, cols=None):
    """A (T, n) tensor's chosen rows and first drawn columns (or the chosen columns)."""
    t = t[rows]
    t = t[:, cols] if cols is not None else t[:, :drawn(t.shape[-1])]
    return [[r4(v) for v in row] for row in t.tolist()]


def trim(d, axes, pieces, ids, prompt_len, run_id, sha, W, must=()):
    T = ids.shape[1]
    if T <= N:
        rows = list(range(T))
    else:   # the chosen positions of this question, then the last rows up to 32
        rows = sorted(set(must))
        for r in range(T - 1, -1, -1):
            if len(rows) >= N:
                break
            if r not in rows:
                rows.append(r)
        rows = sorted(rows)
    named = T > N
    slices, lengths, stats = {}, {}, {}
    probs, scores = d["output.out"][0], d["unembed.out"][0]
    top = probs[prompt_len - 1].topk(TOP).indices
    for tid, t in d.items():
        shape = list(t.shape)
        if tid == "ids":
            s = dict(shape=shape, rows=[[r4(v) for v in t[0, rows].tolist()]])
            if named:
                s["col_ids"] = rows
        elif tid in ("attn.scores", "attn.weights"):
            s = dict(shape=shape, rows=[[r4(v) for v in t[0, 0, r, rows].tolist()] for r in rows])
            if named:
                s["row_ids"], s["col_ids"] = rows, rows
        else:
            s = dict(shape=shape, rows=at(t[0], rows))
            if named:
                s["row_ids"] = rows
            rl = row_lengths(t, axes[tid])
            if rl is not None:
                lengths[tid] = rl
        slices[tid] = s
    for tid, src in (("unembed.top", scores), ("output.top", probs)):
        slices[tid] = dict(shape=[1, T, len(pieces)], rows=at(src, rows, top))
        if named:
            slices[tid]["row_ids"] = rows
    cw = drawn(W.shape[1])
    slices["unembed.top.weight"] = dict(shape=list(W.shape), rows=[[r4(v) for v in W[i, :cw]] for i in top.tolist()])
    for src in ("embed.out", "add1.out"):    # the inputs of the block's two norms, as GPT-2 keeps them
        x = d[src][0]
        stats[src] = dict(mean=[r4(v) for v in x.mean(-1)[rows]], sd=[r4(v) for v in x.std(-1, unbiased=False)[rows]],
                          rms=[r4(v) for v in x.pow(2).mean(-1).sqrt()[rows]])
        if named:
            stats[src]["row_ids"] = rows
    x = d["after_blocks"][0]
    stats["after_blocks"] = dict(mean=[r4(v) for v in x.mean(-1)[rows]], sd=[r4(v) for v in x.std(-1, unbiased=False)[rows]],
                                 rms=[r4(v) for v in x.pow(2).mean(-1).sqrt()[rows]])
    if named:
        stats["after_blocks"]["row_ids"] = rows

    def heads(m):
        out = {}
        for h in range(m.shape[1]):
            g = [[r4(v) for v in m[0, h, r, rows].tolist()] for r in rows]
            out[str(h)] = dict(rows=g, row_ids=rows, col_ids=rows) if named else g
        return out
    attention, attention_scores = {"attn": heads(d["attn.weights"])}, {"attn": heads(d["attn.scores"])}
    H = d["attn.weights"].shape[1]
    hw = d["attn.q"].shape[-1] // H
    c = drawn(d["attn.q"].shape[-1])
    attention_heads = {"attn": {str(h): {p: [[r4(v) for v in row] for row in
                                            d[f"attn.{p}"][0].reshape(T, H, hw)[rows, h, :c].tolist()] for p in "qkv"}
                                for h in range(H)}}
    if named:
        for h in attention_heads["attn"].values():
            h["row_ids"] = rows
    passes = []
    for k in range(T - prompt_len + 1):
        last = prompt_len + k - 1
        tk = probs[last].topk(TOP).indices
        pr = [r for r in rows if r <= last]
        p = {"unembed.top": at(scores, pr, tk), "output.top": at(probs, pr, tk),
             "unembed.top.weight": [[r4(v) for v in W[i, :cw]] for i in tk.tolist()],
             "labels": [word(pieces, i) for i in tk.tolist()]}
        if named:
            p["row_ids"] = pr
        passes.append(p)
    ids_l = ids[0].tolist()
    greedy_right = all(int(probs[i].argmax()) == ids_l[i + 1] for i in range(prompt_len - 1, T - 1))
    labels = [word(pieces, i) for i in top.tolist()]
    return dict(run_id=run_id, sha256=sha, tokens=[word(pieces, i) for i in ids_l], token_ids=ids_l, prompt_tokens=prompt_len,
                slices=slices, attention=attention, attention_scores=attention_scores, attention_heads=attention_heads,
                row_lengths=lengths, row_stats=stats,
                labels={"unembed.top": labels, "output.top": labels, "unembed.top.weight": labels},
                top_by_pass=passes, reply="".join(pieces[i] for i in ids_l[prompt_len:]),
                answered_right=greedy_right)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out):
    out = pathlib.Path(out)
    pic = out / "picture"
    run = yaml.safe_load((pic / "run.yaml").read_text())
    spec = yaml.safe_load(next(pic.glob("*.model.yaml")).read_text())
    axes = {t["id"]: t["axes"] for t in spec["tensors"]}
    pieces = json.loads((pathlib.Path(__file__).with_name("menu.json")).read_text())["pieces"]
    cfg = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else None
    ck = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    c = Mo.Config(**ck["config"])
    snaps = {int(f.stem): f.stem for f in (pic / "snapshots").glob("*.json")}
    sources = sorted((int(f.name.split(".")[0]), f) for f in (out / "picture_raw").glob("*.weights.npz"))
    if not sources:
        sources = [(ck["state"]["step"], out / "final.pt")]
    db = run["drawn_batch"]
    chosen = json.loads((pic / "snapshots" / f"{min(snaps)}.json").read_text())["shares"]["chosen"]
    vdir = pic / "values"
    vdir.mkdir(exist_ok=True)
    written = []
    for step, src in sources:
        net = Mo.GPT(c)
        if src.suffix == ".pt":
            net.load_state_dict(ck["model"])
        else:
            z = np.load(src)
            net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
        net.eval()
        sha = sha256(src)
        run_id = f"{run.get('run_id', out.name)}-step{step}"
        sd = vdir / str(step)
        sd.mkdir(exist_ok=True)
        with torch.no_grad():
            W = net.embed.weight
            # the window check: question alone == question in its window with the question mask (relative gap)
            w0 = db["windows"][0]
            wid = torch.tensor([w0["pieces"]])
            doc = torch.tensor([w0["question"]])
            full = net(wid, mask=Mo.doc_mask(doc, use_flex=False))[0]
            worst = 0.0
            for qi, q in enumerate(db["questions"]):
                if q["window"] != 0:
                    continue
                alone = net(wid[:, q["start"]:q["start"] + q["length"]])[0]
                worst = max(worst, float((alone - full[q["start"]:q["start"] + q["length"]]).abs().max()) / float(alone.abs().max()))
            assert worst < 1e-5, f"step {step}: alone and in-window differ by {worst} (relative)"
            ww = {tid: dict(shape=list(t.shape), rows=keep(corner(t, axes[tid]), t.shape, "weight"))
                  for tid, t in block0_weights(net).items()}
            Fm.write_json("weights", dict(run_id=run_id, sha256=sha, slices=ww), sd / "weights.json")
            right = 0
            for qi, q in enumerate(db["questions"]):
                w = db["windows"][q["window"]]
                must = [c["position"] - q["start"] for c in chosen
                        if c["window"] == q["window"] and q["start"] <= c["position"] < q["start"] + q["length"]]
                ids = torch.tensor([w["pieces"][q["start"]:q["start"] + q["length"]]])
                d = trace(net, ids)
                ref = net(ids)[0]
                gap = float((d["unembed.out"][0] - ref).abs().max()) / float(ref.abs().max())
                assert gap < 1e-5, f"trace differs from the model, q{qi}: relative gap {gap}"
                v = trim(d, axes, pieces, ids, q["sep"] + 1, run_id, sha, W, must)
                right += v["answered_right"]
                Fm.write_json("values", v, sd / f"q{qi}.json", ensure_ascii=False)
        written.append(dict(step=step, snapshot_step=step in snaps, source=src.name, sha256=sha,
                            answered_right=right, alone_vs_window_largest_gap=float(f"{worst:.2g}")))
        print(f"step {step}: {len(db['questions'])} questions, {right} answered right, window gap {worst:.1e}", flush=True)
    note = ("Real numbers from inside the model, in the model-diagram values format. One file per drawn question "
            "(its index in run.yaml drawn_batch.questions) per step, traced with that step's own weights on the question "
            "alone, from its first piece to its end mark; this equals the numbers in its window, because each piece sees "
            "only its own question and rotary depends only on distance (checked on window 0, gap in 'step_details'). Questions "
            "longer than 32 pieces keep 32 rows, named by row_ids: any of the 12 chosen positions in the question, then its last pieces (all its answer pieces) (attention maps also by col_ids). Inside the "
            "blocks the numbers are block 0's. 'reply' is the right answer from the data; top_by_pass shows the model's "
            "own top 8 at each answer place, and answered_right says whether greedy decoding gives the right answer.")
    if sources[0][1].suffix == ".pt":
        note += (f" This run saved full weights only at the end (final.pt, step {sources[0][0]}), so that is the only step; "
                 + ("it is also a snapshot step." if sources[0][0] in snaps else
                    f"it is not a snapshot step (the last snapshot is {max(snaps)})."))
    (vdir / "index.json").write_text(json.dumps(Fm.checked("values_index", dict(
        note=note, steps=[w["step"] for w in written], questions=list(range(len(db["questions"]))),
        step_details=written, block=0)), indent=1, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
