"""Snapshots for the training picture (learn-ai experiment 3, sg-49b14d).

Format: the vault's learn-ai training-picture-design.md, "The snapshot format". Written
into <out>/picture/: <run>.model.yaml, run.yaml, curve.json, snapshots/<step>.json.
world.json is counted separately from the training set (world.py), from run.yaml.

All analysis of the drawn batch runs on a float64 copy of the model, so the checks
(shares add to 1; score slopes equal share - 1 and share; a slow nudge on 3 chosen
weights matches the slope within 1%) test the maths, not rounding. A snapshot whose
checks fail is still written, with its failures listed, and the run's summary counts
them; nothing is relaxed.

The arrows' three directions come from the final model's input table, so during the run
each snapshot keeps its raw arrows in <out>/picture_raw/<step>.npz, and finish() turns
them into shadows once the run has ended.
"""
import base64, copy, json, math, pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

import model as Mo
import formats as Fm
from train import AREAS, Split, WINDOW

R4 = lambda v: float(f"{float(v):.4g}")


def kind_of_piece(p):
    if p.startswith("<"):
        return "mark"
    if len(p) > 1:
        return "word"
    if p.isalpha():
        return "letter"
    if p.isdigit():
        return "digit"
    return "symbol"


def snapshot_steps(total, n=100):
    s = np.unique(np.round(np.geomspace(1, total, n - 1)).astype(int))
    return [0] + [int(x) for x in s]


class Recorder:
    def __init__(self, net, pieces, data, out, total_steps, dev, run_id, commit, seed=7, n_snapshots=100, save_weights=False):
        self.pieces, self.dev, self.run_id, self.commit = pieces, dev, run_id, commit
        self.save_weights = save_weights  # every weight at every snapshot, for the loss surface (landscape.py)
        self.out = pathlib.Path(out) / "picture"
        self.raw = pathlib.Path(out) / "picture_raw"
        (self.out / "snapshots").mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.steps = set(snapshot_steps(total_steps, n_snapshots))
        self.c = net.c
        r = np.random.default_rng(seed)
        inter, extra = Split(pathlib.Path(data) / "interpolate"), Split(pathlib.Path(data) / "extrapolate")
        self.inter, self.extra = inter, extra
        # the drawn batch: one window per area, filled with that area's interpolation questions
        x = np.zeros((8, WINDOW), np.int64); y = np.full((8, WINDOW), -1, np.int64)
        doc = np.zeros((8, WINDOW), np.int64); part = np.zeros((8, WINDOW), np.int8); area = np.full((8, WINDOW), -1, np.int64)
        qlist = []
        for w, a in enumerate(AREAS):
            cand = r.permutation(np.where(inter.area_of_kind[inter.kind] == w)[0])
            p, k = 0, 0
            for qi in cand:
                t = inter.question(int(qi)); L = len(t)
                if p + L > WINDOW:
                    break
                s = int(inter.sep[qi]); k += 1
                x[w, p:p + L] = t; y[w, p:p + L - 1] = t[1:]; doc[w, p:p + L] = k
                part[w, p:p + s] = 1; part[w, p + s:p + L - 1] = 2; area[w, p:p + L] = w
                qlist.append(dict(window=w, start=p, length=L, sep=s, index=int(qi), kind=inter.kinds[inter.kind[qi]],
                                  text="".join(pieces[i] for i in t)))
                p += L
            doc[w, p:] = 1000 + np.arange(WINDOW - p)
        self.batch = dict(x=x, y=y, doc=doc, part=part, area=area)
        self.questions = qlist
        # chosen positions: 3 each of a template word, a question digit, an answer digit, an end mark,
        # each from a different area where possible (the position predicts the piece that follows it)
        chosen, used = [], set()
        tests = [("template word", lambda t, pt: pt == 1 and kind_of_piece(pieces[t]) == "word"),
                 ("question digit", lambda t, pt: pt == 1 and kind_of_piece(pieces[t]) == "digit"),
                 ("answer digit", lambda t, pt: pt == 2 and kind_of_piece(pieces[t]) == "digit"),
                 ("end mark", lambda t, pt: pt == 2 and pieces[t] == "<end>")]
        for name, ok in tests:
            got = 0
            for w in r.permutation(8):
                if got == 3:
                    break
                pos = [i for i in range(WINDOW) if y[w, i] >= 0 and ok(int(y[w, i]), int(part[w, i]))]
                pos = [i for i in pos if (w, i) not in used]
                if pos:
                    i = int(r.choice(pos)); used.add((w, i)); got += 1
                    chosen.append(dict(window=int(w), position=i, what=name, next_piece=pieces[int(y[w, i])]))
        self.chosen = chosen
        # 3 chosen weights: a digit's input arrow, the first block's attention, the last block's computation
        d7 = pieces.index("7")
        self.weights = [dict(table="embed.weight", at=[d7, 0], what="the first number of the input arrow of the digit 7"),
                        dict(table="blocks.0.attn.qkv.weight", at=[0, 0], what="one weight of the first block's attention (query part)"),
                        dict(table=f"blocks.{self.c.n_layer - 1}.down.weight", at=[0, 0], what="one weight of the last block's computation step (down)")]
        # held back: 20 extrapolation questions
        hb = r.choice(extra.n, 20, replace=False)
        self.held = [dict(index=int(i), kind=extra.kinds[extra.kind[i]], sep=int(extra.sep[i]),
                          pieces=[int(t) for t in extra.question(int(i))]) for i in hb]
        # fixed evaluation set for the curve: 200 per area per test set
        self.evalset = {}
        for name, sp in (("interpolate", inter), ("extrapolate", extra)):
            idx = []
            for w in range(8):
                c = np.where(sp.area_of_kind[sp.kind] == w)[0]
                if len(c):
                    idx.append(r.choice(c, 200, replace=False))
            self.evalset[name] = np.concatenate(idx)
        self.curve = dict(train=[], snapshots=[])
        self.failures = {}
        self.pending = None

    # ---------- run.yaml and model.yaml ----------
    def write_run_yaml(self, extra_fields):
        import yaml
        b = self.batch
        windows = []
        for w in range(8):
            windows.append(dict(area=AREAS[w], pieces=[int(t) for t in b["x"][w]],
                                part=["q" if p == 1 else "a" if p == 2 else "-" for p in b["part"][w]],
                                question=[int(d) if d < 1000 else 0 for d in b["doc"][w]]))
        run = dict(run_id=self.run_id, commit=self.commit, dataset="dat-ba8885",
                   menu=[dict(id=i, piece=p, kind=kind_of_piece(p)) for i, p in enumerate(self.pieces)],
                   model=dict(layers=self.c.n_layer, width=self.c.d, heads=self.c.n_head, window=self.c.window, vocab=self.c.vocab),
                   snapshot_steps=sorted(self.steps),
                   drawn_batch=dict(note="8 windows of interpolation test questions, one per area, the same at every snapshot; "
                                         "part q = this position predicts a question piece (or <sep>), a = an answer piece (or <end>); "
                                         "position i predicts the piece at i+1", windows=windows, questions=self.questions),
                   chosen_positions=self.chosen, chosen_weights=self.weights,
                   held_back=[dict(h, text="".join(self.pieces[t] for t in h["pieces"])) for h in self.held],
                   **extra_fields)
        (self.out / "run.yaml").write_text(yaml.safe_dump(Fm.checked("run", run), sort_keys=False, width=200))

    def write_model_yaml(self, name):
        c = self.c
        hd = c.d // c.n_head
        lines = [f"# {name}, a llm, the learn-ai experiment 3 model, written by math-world/snapshots.py from model.py.",
                 "# Same format as the model-diagram generator writes; tokens is the window (several questions packed, each seeing only itself).",
                 f"source: {{model: {name}, run: {self.run_id}, generator_commit: {self.commit}}}",
                 f"axes: {{batch: 8, tokens: {c.window}, vocab: {c.vocab}, width: {c.d}, heads: {c.n_head}, head_width: {hd}, mlp_width: {4 * c.d}}}",
                 "tensors:",
                 "  - {id: ids, axes: [batch, tokens], role: activation, note: 'the text, cut into pieces of the menu, each a number'}",
                 "  - {id: embed.weight, axes: [vocab, width], role: weight, note: one row per piece of the menu}",
                 "  - {id: embed.out, axes: [batch, tokens, width], role: activation}"]
        for n in ("norm1", "norm2"):
            lines += [f"  - {{id: {n}.weight, axes: [width], role: weight}}", f"  - {{id: {n}.bias, axes: [width], role: weight}}",
                      f"  - {{id: {n}.out, axes: [batch, tokens, width], role: activation}}"]
        lines += ["  - {id: attn.q.weight, axes: [width, width], role: weight, note: rows 0 to width-1 of qkv}",
                  "  - {id: attn.k.weight, axes: [width, width], role: weight, note: the next width rows of qkv}",
                  "  - {id: attn.v.weight, axes: [width, width], role: weight, note: the last width rows of qkv}",
                  "  - {id: attn.q, axes: [batch, tokens, width], role: activation, note: 'the queries: what each piece is looking for, after turning by place (rotary)'}",
                  "  - {id: attn.k, axes: [batch, tokens, width], role: activation, note: 'the keys: what each piece offers, after turning by place (rotary)'}",
                  "  - {id: attn.v, axes: [batch, tokens, width], role: activation, note: 'the values: what each piece passes on'}",
                  "  - {id: attn.scores, axes: [batch, heads, tokens, tokens], role: activation, note: 'each query against each key of its own question, earlier pieces only; queries and keys turned by their place (rotary)'}",
                  "  - {id: attn.weights, axes: [batch, heads, tokens, tokens], role: activation, note: each row of scores turned into weights that add up to one}",
                  "  - {id: attn.mixed, axes: [batch, tokens, width], role: activation}",
                  "  - {id: attn.out.weight, axes: [width, width], role: weight}",
                  "  - {id: attn.out, axes: [batch, tokens, width], role: activation, note: what attention adds to the stream}",
                  "  - {id: add1.out, axes: [batch, tokens, width], role: activation}",
                  "  - {id: mlp.up.weight, axes: [mlp_width, width], role: weight}",
                  "  - {id: mlp.pre, axes: [batch, tokens, mlp_width], role: activation, note: 'the first layer''s sums, before the bend'}",
                  "  - {id: mlp.act, axes: [batch, tokens, mlp_width], role: activation, note: after the bend}",
                  "  - {id: mlp.down.weight, axes: [width, mlp_width], role: weight}",
                  "  - {id: mlp.out, axes: [batch, tokens, width], role: activation}",
                  "  - {id: add2.out, axes: [batch, tokens, width], role: activation}",
                  f"  - {{id: after_blocks, axes: [batch, tokens, width], role: activation, note: the stream after all {c.n_layer} blocks}}",
                  "  - {id: norm.weight, axes: [width], role: weight}", "  - {id: norm.bias, axes: [width], role: weight}",
                  "  - {id: norm.out, axes: [batch, tokens, width], role: activation}",
                  "  - {id: unembed.out, axes: [batch, tokens, vocab], role: activation, note: a score for every piece of the menu}",
                  "  - {id: output.out, axes: [batch, tokens, vocab], role: activation, note: the scores turned into shares that add up to one}",
                  "  - {id: unembed.top, axes: [batch, tokens, vocab], role: activation, note: 'the scores, at the columns of the last question row''s top 8 pieces; values.labels names them'}",
                  "  - {id: output.top, axes: [batch, tokens, vocab], role: activation, note: 'the shares, at the same 8 columns'}",
                  "  - {id: unembed.top.weight, axes: [vocab, width], role: weight, note: the rows of the table for those 8 pieces}",
                  "ops:",
                  "  - {id: tokens_in, name: The pieces, kind: input, in: [], out: [ids], weights: [], note: 'questions and answers cut into words, letters, digits and symbols'}",
                  "  - {id: embed, name: Piece to row, kind: embed, in: [ids], out: [embed.out], weights: [embed.weight]}",
                  "  - {id: norm1, name: Layer norm, kind: norm, in: [embed.out], out: [norm1.out], weights: [norm1.weight, norm1.bias], block: block}",
                  f"  - {{id: attn, name: Attention, kind: attention, in: [norm1.out], out: [attn.out], weights: [attn.q.weight, attn.k.weight, attn.v.weight, attn.out.weight], block: block, mask: causal, heads: {c.n_head}, note: 'place given by turning queries and keys (rotary), not by an added table'}}",
                  "  - {id: add1, name: Add to the stream, kind: add, in: [embed.out, attn.out], out: [add1.out], weights: [], block: block}",
                  "  - {id: norm2, name: Layer norm, kind: norm, in: [add1.out], out: [norm2.out], weights: [norm2.weight, norm2.bias], block: block}",
                  "  - {id: mlp, name: MLP + GELU, kind: mlp, in: [norm2.out], out: [mlp.out], weights: [mlp.up.weight, mlp.down.weight], block: block, act: GELU}",
                  "  - {id: add2, name: Add to the stream, kind: add, in: [add1.out, mlp.out], out: [add2.out], weights: [], block: block}",
                  "  - {id: norm, name: Final layer norm, kind: norm, in: [after_blocks], out: [norm.out], weights: [norm.weight, norm.bias]}",
                  "  - {id: unembed, name: Score per piece, kind: unembed, in: [norm.out], out: [unembed.out], weights: [embed.weight], note: 'the same table as the piece table, used the other way'}",
                  "  - {id: output, name: Share of each piece, kind: output, in: [unembed.out], out: [output.out], weights: [], note: softmax}",
                  "blocks:",
                  f"  - {{id: block, name: Block, ops: [norm1, attn, add1, norm2, mlp, add2], repeat: {c.n_layer}}}",
                  "stream: [embed.out, add1.out, add2.out, after_blocks]",
                  "steps:",
                  f"  - {{id: tokens_in, name: The pieces, text: 'Each question and its answer are cut into pieces: whole words, single letters, single digits and single symbols, {c.vocab} in all.'}}",
                  f"  - {{id: embed, name: Piece to row, text: 'Each piece picks its own row of {c.d} numbers from a table with one row for each piece.'}}",
                  "  - {id: norm1, name: Layer norm, text: 'Each row is moved to average zero and scaled to spread one, then given this norm''s own scale and shift.'}",
                  f"  - {{id: attn, name: Attention, text: 'Each piece makes a query, a key and a value; its query is compared with the keys of itself and the pieces before it in the same question, and it takes a weighted mix of their values. {c.n_head} heads do this side by side, each {hd} numbers wide.'}}",
                  "  - {id: add1, name: Add to the stream, text: 'What attention found is added onto the stream.'}",
                  "  - {id: norm2, name: Layer norm, text: 'Each row is moved to average zero and scaled to spread one, then given this norm''s own scale and shift.'}",
                  f"  - {{id: mlp, name: MLP + GELU, text: 'Each row, on its own, is widened to {4 * c.d} numbers, bent by GELU, and brought back to {c.d}.'}}",
                  "  - {id: add2, name: Add to the stream, text: 'What the MLP found is added onto the stream.'}",
                  f"  - {{id: block, name: Block, text: 'These steps run {c.n_layer} times, one block after another, each with its own weights.'}}",
                  "  - {id: norm, name: Final layer norm, text: 'At the end, each row is moved to average zero and scaled to spread one.'}",
                  f"  - {{id: unembed, name: Score per piece, text: 'Each final row is compared with every row of the piece table, giving a score for each of the {c.vocab} pieces.'}}",
                  "  - {id: output, name: Share of each piece, text: 'The scores are turned into shares that add up to one; the right next piece''s share is what training pushes up.'}"]
        import yaml
        Fm.checked("model", yaml.safe_load("\n".join(lines)))
        (self.out / f"{name}.model.yaml").write_text("\n".join(lines) + "\n")

    # ---------- per snapshot ----------
    def analyse(self, step, net, pieces_read, eval_fn):
        """Drawn-batch analysis at `step` (weights after `step` updates). Called before the next update."""
        dev = self.dev
        n64 = copy.deepcopy(net)
        if dev.startswith("mps"):  # no float64 on Apple GPUs
            n64 = n64.to("cpu")
        n64 = n64.to(torch.float64)
        Mo.PLAIN_ATTENTION = True
        try:
            self._analyse(step, net, n64, pieces_read, eval_fn)
        finally:
            Mo.PLAIN_ATTENTION = False

    def _analyse(self, step, net, n64, pieces_read, eval_fn):
        dev = self.dev
        d64 = next(n64.parameters()).device
        b = self.batch
        x = torch.from_numpy(b["x"]).to(d64); y = torch.from_numpy(b["y"]).to(d64)
        mask = Mo.doc_mask(torch.from_numpy(b["doc"]).to(d64), False)
        scored = (y >= 0)
        fails = []

        # forward with the scores kept, so their slopes can be read
        hidden = {}
        h = n64.embed(x)
        T = x.shape[1]
        cos, sin = Mo.rotary(T, self.c.d // self.c.n_head, d64)
        for blk in n64.blocks:
            h = blk(h, cos, sin, mask)
        hn = n64.norm(h)
        scores = hn @ n64.embed.weight.T
        scores.retain_grad()
        logp = F.log_softmax(scores, -1)
        shares = logp.exp()
        loss_pos = -logp.gather(-1, y.clamp(min=0)[..., None])[..., 0] * scored
        n_scored = scored.sum()
        mean_loss = loss_pos.sum() / n_scored
        n64.zero_grad()
        mean_loss.backward()
        # check 1: shares add to 1 everywhere
        err = (shares.sum(-1) - 1).abs().max().item()
        if err > 1e-9:
            fails.append(f"shares add to 1: worst {err:.3g}")
        # check 2: slope on the scores of position i's loss = share - 1 on the right piece, share elsewhere
        # (scores.grad is the slope of the mean loss, i.e. per-position slope / n_scored)
        expect = shares.detach().clone()
        expect.scatter_add_(-1, y.clamp(min=0)[..., None], -torch.ones_like(expect[..., :1]))
        expect = expect * scored[..., None]
        got = scores.grad * n_scored
        err = (got - expect).abs().max().item()
        if err > 1e-9:
            fails.append(f"score slopes equal share - 1 and share: worst {err:.3g}")

        # per-position shares for the drawing
        sh = shares.detach().cpu().numpy(); lp = loss_pos.detach().cpu().numpy()
        top = np.argsort(-sh, -1)[..., :16]
        pos_records = []
        for w in range(8):
            row = []
            for i in range(T):
                if not scored[w, i]:
                    row.append(None); continue
                t = top[w, i]
                row.append([R4(sh[w, i, b["y"][w, i]]), R4(lp[w, i]), [int(v) for v in t], [R4(sh[w, i, v]) for v in t]])
            pos_records.append(row)
        chosen = []
        for cp in self.chosen:
            w, i = cp["window"], cp["position"]
            chosen.append(dict(window=w, position=i, shares=[R4(v) for v in sh[w, i]],
                               score_slopes=[R4(v) for v in got[w, i].detach().cpu().numpy()]))

        # few weights: averaged slope (backward), each scored piece's own slope (forward-mode, one pass per weight),
        # and the slow nudge check
        params = dict(n64.named_parameters())
        few = []
        for cw in self.weights:
            name, (r_, c_) = cw["table"], cw["at"]
            W = params[name]
            avg = W.grad[r_, c_].item()
            tangent = torch.zeros_like(W); tangent[r_, c_] = 1.0

            def per_pos(Wv):
                s = functional_call(n64, {**{k: v.detach() for k, v in params.items()}, name: Wv}, (x, mask))
                lpp = F.log_softmax(s, -1)
                return -lpp.gather(-1, y.clamp(min=0)[..., None])[..., 0] * scored

            with torch.no_grad():
                _, d_pos = jvp(per_pos, (W.detach(),), (tangent,))
                eps = 1e-4 * max(1.0, abs(W[r_, c_].item()))
                Wp = W.detach().clone(); Wp[r_, c_] += eps
                Wm = W.detach().clone(); Wm[r_, c_] -= eps
                nudge = ((per_pos(Wp).sum() - per_pos(Wm).sum()) / n_scored / (2 * eps)).item()
            each = (d_pos[scored]).cpu().numpy()
            mean_each = float(each.sum() / n_scored.item())
            if abs(mean_each - avg) > 1e-9 * max(1.0, abs(avg)) + 1e-12:
                fails.append(f"{name}: each piece's slopes do not add to the averaged slope ({mean_each:.6g} vs {avg:.6g})")
            if abs(nudge - avg) > 0.01 * abs(avg) + 1e-10:
                fails.append(f"{name}: slow nudge {nudge:.6g} vs slope {avg:.6g}, more than 1% apart")
            few.append(dict(table=name, at=[r_, c_], weight=R4(W[r_, c_].item()), averaged_slope=R4(avg), nudge_slope=R4(nudge),
                            each_piece=[R4(v) for v in each]))

        # held back: share of the right piece at each answer position
        held = []
        with torch.no_grad():
            for hq in self.held:
                t = torch.tensor(hq["pieces"], device=d64)[None]
                s = n64(t)[0]
                p = F.softmax(s, -1)
                st = hq["sep"]
                held.append([R4(p[i, hq["pieces"][i + 1]].item()) for i in range(st, len(hq["pieces"]) - 1)])

        # raw arrows, turned into shadows at the end
        if self.save_weights:
            np.savez(self.raw / f"{step}.weights.npz",
                     **{k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()})
        np.savez(self.raw / f"{step}.npz", embed=n64.embed.weight.detach().cpu().numpy().astype(np.float32),
                 outputs=np.stack([hn[cp["window"], cp["position"]].detach().cpu().numpy() for cp in self.chosen]).astype(np.float32))

        # curve: loss and accuracy per area on the fixed evaluation set
        ev = eval_fn(net, self.evalset)
        self.curve["snapshots"].append(dict(step=step, pieces_read=pieces_read, **ev))

        self.pending = dict(step=step, pieces_read=int(pieces_read), drawn_loss=R4(mean_loss.item()),
                            shares=dict(note="per window, per position: [share of the right piece, its loss, top 16 piece ids, their shares]; null where nothing is scored",
                                        positions=pos_records, chosen=chosen),
                            few_weights=few, held_back=held, checks=dict(passed=not fails, failures=fails))
        Mo.PLAIN_ATTENTION = False
        if fails:
            self.failures[step] = fails

    def tables(self, net, grads, before, clip_scale):
        """Called after the training update of the snapshot's step: sizes of averaged slope, change and weights."""
        if self.pending is None:
            return
        rec = []
        for name, p in net.named_parameters():
            g = grads.get(name)
            rec.append(dict(table=name, **table_place(name), slope_size=R4(g) if g is not None else None,
                            change_size=R4((p.detach().float() - before[name]).norm().item()),
                            weight_size=R4(p.detach().float().norm().item())))
        self.pending["tables"] = dict(note="slope_size: size (root of sum of squares) of the slope averaged over the training batch, before clipping; "
                                           "change_size: of this step's change; embed.weight is both the input lookup and the output table (tied)",
                                      clip_scale=R4(clip_scale), entries=rec)
        self.flush()

    def no_update(self, net):
        """The last snapshot has no training step after it, so only the weights' sizes are recorded."""
        if self.pending is None:
            return
        self.pending["tables"] = dict(note="the end of training: no update follows, so slope_size and change_size are empty",
                                      clip_scale=None,
                                      entries=[dict(table=n, **table_place(n), slope_size=None, change_size=None,
                                                    weight_size=R4(p.detach().float().norm().item()))
                                               for n, p in net.named_parameters()])
        self.flush()

    def flush(self):
        if self.pending is None:
            return
        p = self.out / "snapshots" / f"{self.pending['step']}.json"
        # the arrows are added at the end (finish), once the three directions are fixed; until then the rest of the
        # file is checked with zero arrows in their place, so a drift fails at the first snapshot, not after training
        n = len(self.pieces)
        Fm.checked("snapshot", dict(self.pending, arrows=dict(note="", share_of_spread_held=0.0, pieces=[[0.0] * 3] * n,
                                                              chosen_outputs=[[0.0] * 3] * len(self.chosen))))
        p.write_text(json.dumps(self.pending, separators=(",", ":"), allow_nan=False))
        self.pending = None
        Fm.write_json("curve", self.curve, self.out / "curve.json")

    def log_train(self, rec):
        self.curve["train"].append(dict(step=rec["step"], pieces_read=rec["pieces"], loss=R4(rec["loss"]),
                                        question_loss=R4(rec["q_loss"]), answer_loss=R4(rec["a_loss"]),
                                        answer_loss_by_area={k: R4(v) for k, v in rec.get("a_loss_by_area", {}).items()}))

    def finish(self, net):
        """Fix the three directions from the final input table and write every snapshot's arrows as shadows."""
        write_input_tables(self.raw, self.out)
        final = net.embed.weight.detach().float().cpu().numpy()
        mu = final.mean(0)
        u, s, vt = np.linalg.svd(final - mu, full_matrices=False)
        dirs = vt[:3]
        held = float((s[:3] ** 2).sum() / (s ** 2).sum())
        for f in sorted((self.out / "snapshots").glob("*.json")):
            step = int(f.stem)
            raw = np.load(self.raw / f"{step}.npz")
            d = json.loads(f.read_text())
            e = (raw["embed"] - mu) @ dirs.T
            o = (raw["outputs"] - mu) @ dirs.T
            d["arrows"] = dict(note="every piece's input arrow, and the output arrow at each chosen position, as shadows on the three directions "
                                    "in which the final model's input table spreads the most (fixed for every snapshot)",
                               share_of_spread_held=R4(held), pieces=[[R4(v) for v in r] for r in e],
                               chosen_outputs=[[R4(v) for v in r] for r in o])
            Fm.write_json("snapshot", d, f)
        return dict(snapshots=len(list((self.out / "snapshots").glob("*.json"))), failed=self.failures, share_of_spread_held=held)


_OP_OF = {"n1": "norm1", "n2": "norm2", "attn": "attn", "up": "mlp", "down": "mlp"}


def table_place(name):
    """Where a weight table sits in the run's .model.yaml: the op's id, and the 0-based block (None outside the blocks)."""
    parts = name.split(".")
    if parts[0] == "blocks":
        return dict(op=_OP_OF[parts[2]], block=int(parts[1]))
    return dict(op={"embed": "embed", "norm": "norm"}[parts[0]], block=None)


def add_table_places(picture):
    """Write op and block on every tables entry of snapshots already on disk (runs made before table_place existed)."""
    for f in sorted((pathlib.Path(picture) / "snapshots").glob("*.json")):
        d = json.loads(f.read_text())
        for e in d.get("tables", {}).get("entries", []):
            e.update(table_place(e["table"]))
        Fm.write_json("snapshot", d, f)


def write_input_tables(raw, out):
    """The whole input table at every snapshot, for the picture's bar field: picture/input_table/<step>.f16,
    little-endian float16, one row per menu piece in menu order, row after row; index.json says the shape."""
    raw, out = pathlib.Path(raw), pathlib.Path(out) / "input_table"
    out.mkdir(parents=True, exist_ok=True)
    steps, shape, top = [], None, 0.0
    for f in sorted(raw.glob("*.npz"), key=lambda p: int(p.name.split(".")[0])):
        if f.name.endswith(".weights.npz"):
            continue
        e = np.load(f)["embed"].astype(np.float32)
        step = int(f.name.split(".")[0])
        b = e.astype("<f2").tobytes()
        (out / f"{step}.f16").write_bytes(b)
        Fm.write_json("input_table", dict(rows=e.shape[0], columns=e.shape[1], dtype="float16",
                                          base64=base64.b64encode(b).decode("ascii")), out / f"{step}.json")
        steps.append(step); shape = list(e.shape); top = max(top, float(np.abs(e).max()))
    idx = Fm.checked("input_table_index", dict(
        note="the input table (each menu piece's arrow) at each snapshot step; float16, little-endian, rows in menu order; "
             "<step>.f16 holds the bytes, <step>.json the same bytes in standard base64 (for folders that serve text only)",
        rows=shape[0], columns=shape[1], dtype="float16", steps=steps, largest_size=round(top, 4)))
    (out / "index.json").write_text(json.dumps(idx, indent=1, allow_nan=False))


if __name__ == "__main__":
    import sys
    write_input_tables(sys.argv[1], sys.argv[2])  # python snapshots.py <out>/picture_raw <out>/picture
    add_table_places(sys.argv[2])
