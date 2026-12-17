"""Many attempts per question, sampled at once (learn-ai experiment 4).

Prompts are sorted by length and padded on the left, so thousands of attempts share one batch whatever their prompts'
lengths (evaluate.py groups by exact length, which leaves small batches when there are few questions per length). Rotary
positions depend only on distance, so padding on the left, hidden by the mask, changes nothing. Each prompt is read once
and its cache is copied for its k attempts. Rows that have said <end> leave the batch once they are half of it.
"""
import numpy as np
import torch

END, PAD = 1, 0


def chunks(lengths, k, c, new, batch, cache_gb, width):
    """Split questions, longest first, so each chunk's attempts and cache fit. width: bytes per cached number."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    i = 0
    while i < len(order):
        P = int(lengths[order[i]])
        rows = min(batch, int(cache_gb * 1e9 / (c.n_layer * 2 * c.d * width * (P + new + 40))))
        m = max(1, rows // k)
        yield order[i:i + m]
        i += m


@torch.no_grad()
def sample(net, prompts, golds, k, temperature, dev, new=100, batch=16384, cache_gb=24, bf16=False, gen=None):
    """prompts, golds: lists of piece ids (a prompt ends with <sep>, a gold with <end>). temperature 0 is greedy.

    Returns tokens (n, k, new; PAD after <end>), length (n, k; <end> counted), right (n, k; every piece and <end>
    match) and stopped (n, k; never said <end> within `new` pieces, which counts as wrong)."""
    n = len(prompts)
    tokens = np.zeros((n, k, new), np.int64)
    length, right, stopped = np.zeros((n, k), np.int64), np.zeros((n, k), bool), np.zeros((n, k), bool)
    half = bf16 and str(dev).startswith("cuda")
    for js in chunks([len(p) for p in prompts], k, net.c, min(new, 40), batch, cache_gb, 2 if half else 4):
        P, m = max(len(prompts[j]) for j in js), len(js)
        x, ok = np.zeros((m, P), np.int64), np.zeros((m, P), bool)
        for r, j in enumerate(js):
            p = prompts[j]
            x[r, P - len(p):], ok[r, P - len(p):] = p, True
        even = bool(ok.all())
        ok = torch.from_numpy(ok).to(dev)
        mask = None
        if not even:  # a pad place sees itself, or its row of shares would be 0/0
            causal = torch.ones(P, P, dtype=torch.bool, device=dev).tril()
            mask = ((ok[:, None, :] & causal) | torch.eye(P, dtype=torch.bool, device=dev))[:, None]
        cache = [dict() for _ in net.blocks]

        def pick(s):
            s = s.float()
            if temperature == 0:
                return s.argmax(-1)
            u = torch.rand(s.shape, device=s.device, generator=gen).clamp_(1e-20, 1 - 1e-7)
            return (s / temperature - torch.log(-torch.log(u))).argmax(-1)  # Gumbel: a draw from the shares

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
            s = net(torch.from_numpy(x).to(dev), mask, cache=cache)[:, -1]
            s = s.repeat_interleave(k, 0)
            for c in cache:
                c["k"], c["v"] = c["k"].repeat_interleave(k, 0), c["v"].repeat_interleave(k, 0)
            seen = torch.cat([ok, ok.new_ones(m, new)], 1).repeat_interleave(k, 0)
            rows = torch.arange(m * k, device=dev)
            out = torch.full((m * k, new), PAD, dtype=torch.long, device=dev)
            nxt = pick(s)
            out[:, 0] = nxt
            done = nxt == END
            for t in range(1, new):
                left = len(rows) - int(done.sum())
                if left == 0:
                    break
                if left <= len(rows) // 2:
                    keep = (~done).nonzero()[:, 0]
                    rows, nxt, done, seen = rows[keep], nxt[keep], done[keep], seen[keep]
                    for c in cache:
                        c["k"], c["v"] = c["k"][keep], c["v"][keep]
                s = net(nxt[:, None], None if even else seen[:, None, None, :P + t], cache=cache, start=P + t - 1)[:, -1]
                nxt = torch.where(done, PAD, pick(s))
                out[rows, t] = nxt
                done |= nxt == END
        g = np.full((m, new), PAD, np.int64)
        for r, j in enumerate(js):
            g[r, :min(new, len(golds[j]))] = golds[j][:new]
        g = torch.from_numpy(g).to(dev)
        fits = torch.tensor([len(golds[j]) <= new for j in js], device=dev)
        hit = (out.view(m, k, new) == g[:, None]).all(-1) & fits[:, None]
        ended = (out == END).any(-1)
        L = torch.where(ended, (out == END).int().argmax(-1) + 1, new)
        tokens[js] = out.view(m, k, new).cpu().numpy()
        length[js] = L.view(m, k).cpu().numpy()
        right[js] = hit.cpu().numpy()
        stopped[js] = (~ended).view(m, k).cpu().numpy()
    return dict(tokens=tokens, length=length, right=right, stopped=stopped)
