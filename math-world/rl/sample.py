"""Many attempts per question, sampled at once (learn-ai experiment 4).

Prompts are sorted by length and padded on the left, so thousands of attempts share one batch whatever their prompts'
lengths (evaluate.py groups by exact length, which leaves small batches when there are few questions per length). Rotary
positions depend only on distance, so padding on the left, hidden by the mask, changes nothing. Each prompt is read once
and its cache is copied for its k attempts. Rows that have said <end> leave the batch once they are half of it.

Questions with answers of like length share a batch, so a batch is not kept going by a few long answers.

Batches keep to a few sizes (GRID): attempts are filled up to a round number with rows that count as finished, and lengths
to a multiple of 16 that the mask hides. The H100's attention (cuDNN) seems to be set up anew for each size it has not met,
and in training nearly every pass was a new one.

The attempts' cache lives in memory set aside once and used again by every later call (Room). Before, each call took
and gave back tens of GB in pieces of ever new sizes, and the first 30M trial ran out of memory in the gaps.
"""
import time

import numpy as np
import torch

END, PAD = 1, 0


GRID = True
READ_PLACES = 131072  # prompts times length read in one pass: about 8 GB for the 30M model in float32, beside the cache


def even_rows(r):
    """The next round number of attempts: powers of two up to 1,024, then multiples of 1,024."""
    if not GRID:
        return r
    return max(64, 1 << (r - 1).bit_length()) if r <= 1024 else -(-r // 1024) * 1024


def even_length(t):
    return -(-t // 16) * 16 if GRID else t


class Room:
    """Memory for the cache, one strip per layer for keys and one for values, taken whole the first time (`budget` numbers
    a strip) and kept. The first 30M trial ran out of memory at step 306 with 24 GB lost in gaps between pieces."""
    def __init__(self):
        self.strips, self.size = [], 0

    def views(self, c, rows, T, dtype, dev, budget=0):
        shape = (rows, c.n_head, T, c.d // c.n_head)
        need = rows * T * c.d
        if need > self.size or self.strips[0][0].dtype != dtype or self.strips[0][0].device.type != torch.device(dev).type:
            self.strips = []  # given back before the larger one is taken
            self.size = max(need, budget)
            self.strips = [[torch.zeros(self.size, dtype=dtype, device=dev) for _ in "kv"] for _ in range(c.n_layer)]
        return [tuple(t[:need].view(shape) for t in pair) for pair in self.strips]


ROOM = Room()


def squeeze(cache, keep, n, block=1024):
    """Keep only rows `keep` (rising), moved to the front in place. A row only ever moves forward, so going block by block
    never overwrites one that is still to be read, and the copies on the way stay small."""
    for c in cache:
        for name in "kv":
            t = c[name]
            for i in range(0, len(keep), block):
                part = keep[i:i + block]
                t[i:i + len(part), :, :n] = t[part, :, :n]
            c[name] = t[:len(keep)]


def chunks(prompts, answers, k, c, new, batch, cache_gb, width, tight=False):
    """Split questions, longest answers first and then longest prompts, so each chunk's attempts and cache fit.
    prompts, answers: their lengths. width: bytes per cached number. tight: room only for the longest right answer."""
    order = np.lexsort((-np.asarray(prompts), -np.asarray(answers)))
    places = cache_gb * 1e9 / (c.n_layer * 2 * c.d * width)  # attempts times length
    i = 0
    while i < len(order):
        j, P = i, 0
        room = min(new, int(answers[order[i]])) if tight else new
        while j < len(order):
            longest = max(P, int(prompts[order[j]]))
            rows = even_rows((j - i + 1) * k)
            if j > i and (rows // k * even_length(longest) > READ_PLACES or rows > batch or rows * even_length(even_length(longest) + room) > places):
                break
            j, P = j + 1, longest
        yield order[i:j]
        i = j


@torch.no_grad()
def sample(net, prompts, golds, k, temperature, dev, new=100, batch=20480, cache_gb=24, bf16=False, gen=None,
           tight=False):
    """prompts, golds: lists of piece ids (a prompt ends with <sep>, a gold with <end>). temperature 0 is greedy.

    tight: stop each batch at its longest right answer. An attempt still writing then cannot match exactly, so `right` is
    the same; `stopped` then only says that it was cut there.

    Returns tokens (n, k, new; PAD after <end>), length (n, k; <end> counted), right (n, k; every piece and <end>
    match), stopped (n, k; never said <end> within `new` pieces, which counts as wrong), and work: the chunks, the decoding
    passes, and the seconds spent reading prompts and decoding."""
    n = len(prompts)
    tokens = np.zeros((n, k, new), np.int64)
    length, right, stopped = np.zeros((n, k), np.int64), np.zeros((n, k), bool), np.zeros((n, k), bool)
    work = dict(chunks=0, passes=0, read_s=0.0, decode_s=0.0)
    half = bf16 and str(dev).startswith("cuda")
    whole = new
    for js in chunks([len(p) for p in prompts], [len(g) for g in golds], k, net.c, whole, batch, cache_gb, 2 if half else 4, tight):
        new = min(whole, max(len(golds[j]) for j in js)) if tight else whole
        P, real = even_length(max(len(prompts[j]) for j in js)), len(js)
        m = -(-even_rows(real * k) // k)  # the last m - real prompts only fill the batch up
        t0 = time.time()
        x, ok = np.zeros((m, P), np.int64), np.zeros((m, P), bool)
        for r, j in enumerate(js):
            p = prompts[j]
            x[r, P - len(p):], ok[r, P - len(p):] = p, True
        x[real:], ok[real:] = x[0], ok[0]
        even = bool(ok.all()) and not GRID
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
            # in bfloat16 when decoding in it: attention turns keys to bfloat16 anyway, but the rotary step hands them over
            # in float32, and kept so they took twice the room planned (the second 30M trial ran out of memory)
            room = ROOM.views(net.c, m * k, even_length(P + new), torch.bfloat16 if half else cache[0]["k"].dtype, dev,
                              int(cache_gb * 1e9 / (net.c.n_layer * 2 * (2 if half else 4))) if str(dev).startswith("cuda") else 0)
            for c, (rk, rv) in zip(cache, room):
                for name, t in (("k", rk), ("v", rv)):
                    t.view(m, k, *t.shape[1:])[:, :, :, :P] = c[name][:, None, :, :P]
                    c[name] = t
            seen = torch.cat([ok, ok.new_zeros(m, even_length(P + new) - P)], 1).repeat_interleave(k, 0)
            rows = torch.arange(m * k, device=dev)
            out = torch.full((m * k, new), PAD, dtype=torch.long, device=dev)
            nxt = pick(s)
            out[:, 0] = nxt
            done = nxt == END
            done[real * k:] = True
            t1 = None
            for t in range(1, new):
                left = len(rows) - int(done.sum())
                t1 = t1 or time.time()  # after the first wait for the GPU, so reading's time is its own
                if left == 0:
                    break
                size = even_rows(left)
                if size <= len(rows) // 2:
                    keep = (~done).nonzero()[:, 0]
                    if size > left:  # finished rows stay to fill the batch up
                        keep = torch.cat([keep, done.nonzero()[:size - left, 0]]).sort().values
                    rows, nxt, done, seen = rows[keep], nxt[keep], done[keep], seen[keep]
                    squeeze(cache, keep, P + t - 1)
                seen[:, P + t - 1] = True
                upto = even_length(P + t)
                for c in cache:
                    c["upto"] = upto
                s = net(nxt[:, None], None if even else seen[:, None, None, :upto], cache=cache, start=P + t - 1)[:, -1]
                nxt = torch.where(done, PAD, pick(s))
                out[rows, t] = nxt
                done |= nxt == END
                work["passes"] += 1
        out, m = out[:real * k], real
        g = np.full((m, new), PAD, np.int64)
        for r, j in enumerate(js):
            g[r, :min(new, len(golds[j]))] = golds[j][:new]
        g = torch.from_numpy(g).to(dev)
        fits = torch.tensor([len(golds[j]) <= new for j in js], device=dev)
        hit = (out.view(m, k, new) == g[:, None]).all(-1) & fits[:, None]
        ended = (out == END).any(-1)
        L = torch.where(ended, (out == END).int().argmax(-1) + 1, new)
        tokens[js, :, :new] = out.view(m, k, new).cpu().numpy()
        length[js] = L.view(m, k).cpu().numpy()
        right[js] = hit.cpu().numpy()
        stopped[js] = (~ended).view(m, k).cpu().numpy()
        work["chunks"] += 1
        work["read_s"] += (t1 or time.time()) - t0
        work["decode_s"] += time.time() - (t1 or time.time())
    return dict(tokens=tokens, length=length, right=right, stopped=stopped, work=work)
