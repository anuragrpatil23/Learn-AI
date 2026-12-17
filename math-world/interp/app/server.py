"""The scanner's server (learn-ai experiment 5): ask the 30M maths model a question, send back everything that fired.

  interp/app/run.sh            # then open http://127.0.0.1:8130

Standard library only, on this laptop only. POST /api/run {"a": question, "b": question or ""} answers with one binary
block: 4 bytes (length of the JSON), the JSON, then float32 arrays the JSON points at:
  mlp   piece, layer, 2048        every neuron after GELU
  head  piece, layer, 8           size (length) of what each head adds to the stream at that piece
  att   layer, 8, piece, piece    how much the first piece looks at the second
  res   piece, layer              size of the stream after each block
With two questions, also the rows that pair their pieces, and per row: headdiff, resdiff (length of the difference
between the two questions' vectors, since two heads can write equally much and still write different things).
"""
import argparse, json, pathlib, struct, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hooks import END, ROOT, SEP, Lens  # noqa: E402
import menu as Me  # noqa: E402

OUT = HERE.parent / "out"
STOP, LONGEST = 100, 250
LOCK = threading.Lock()


class BadQuestion(Exception):
    pass


def top(L, logits, k):
    """Per position, the k most likely next pieces with their shares."""
    best = logits.float().softmax(-1).topk(k)
    return [[[L.pieces[i], round(s, 4)] for i, s in zip(ids, shares)]
            for ids, shares in zip(best.indices.tolist(), best.values.tolist())]


@torch.no_grad()
def scan(L, q):
    cut = Me.cut(q, "", L.words)
    unknown = sorted({p for p in cut if p not in L.index})
    if unknown:
        raise BadQuestion("Not on the model's menu, so it can't be read: " + "  ".join(unknown))
    if len(cut) > LONGEST:
        raise BadQuestion(f"That is {len(cut)} pieces; the scanner stops at {LONGEST}.")
    ids = [L.index[p] for p in cut] + [SEP]
    nq, ended = len(ids), False
    for _ in range(STOP):  # greedy, as chat.py
        nxt = int(L.run_ids([ids], keep=()).logits[0, -1].argmax())
        if nxt == END:
            ended = True
            break
        ids.append(nxt)
    # One pass over the whole text gives the same numbers as each step did, because a piece only looks back.
    t = L.run_ids([ids])
    heads = torch.stack([t.head_out(l)[0] for l in range(L.c.n_layer)], 1)  # piece, layer, head, 512
    res = torch.stack([r[0] for r in t.resid], 1)                           # piece, layer, 512
    lens = [top(L, L.net.norm(res[:, l]) @ L.net.embed.weight.T, 2) for l in range(L.c.n_layer)]
    info = dict(question=q, pieces=[L.pieces[i] for i in ids], nq=nq, answer=L.decode(ids[nq:]), ended=ended,
                top=top(L, t.logits[0], 5), lens=lens,
                spelled=[w for w, cand in Me.runs(q, "") if cand and w not in L.words])
    arrays = dict(mlp=torch.stack([m[0] for m in t.mlp], 1), head=heads.norm(dim=-1),
                  att=torch.stack([p[0] for p in t.pattern]), res=res.norm(dim=-1))
    return info, arrays, heads, res


def pair(a, b, na, nb):
    """Rows of (place in a, place in b). Question pieces pair when they are the same piece in the same order (the
    longest such matching); a stretch between matches pairs one to one when both sides have equally many pieces.
    <sep> pairs with <sep>, and answer pieces pair by their place in the answer."""
    x, y = a[:na - 1], b[:nb - 1]
    n, m = len(x), len(y)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = best[i + 1][j + 1] + 1 if x[i] == y[j] else max(best[i + 1][j], best[i][j + 1])
    rows, i, j, gap_a, gap_b = [], 0, 0, [], []

    def close():
        if len(gap_a) == len(gap_b):
            rows.extend(zip(gap_a, gap_b))
        else:
            rows.extend((g, None) for g in gap_a)
            rows.extend((None, g) for g in gap_b)
        gap_a.clear(), gap_b.clear()

    while i < n or j < m:
        if i < n and j < m and x[i] == y[j]:  # taking a match at once never shortens the matching
            close()
            rows.append((i, j))
            i, j = i + 1, j + 1
        elif j == m or (i < n and best[i + 1][j] >= best[i][j + 1]):
            gap_a.append(i)
            i += 1
        else:
            gap_b.append(j)
            j += 1
    close()
    rows.append((na - 1, nb - 1))
    for k in range(max(len(a) - na, len(b) - nb)):
        rows.append((na + k if na + k < len(a) else None, nb + k if nb + k < len(b) else None))
    return rows


def difference(x, y, rows):
    out = torch.zeros(len(rows), *x.shape[1:-1])
    for r, (i, j) in enumerate(rows):
        if i is not None and j is not None:
            out[r] = (x[i] - y[j]).norm(dim=-1).cpu()
    return out


def answer(L, scale, qa, qb):
    with LOCK:
        runs = [scan(L, q) for q in (qa, qb) if q]
        arrays = [(name, k, t.cpu()) for k, r in enumerate(runs) for name, t in r[1].items()]
        head = dict(layers=L.c.n_layer, heads=L.c.n_head, neurons=4 * L.c.d, runs=[r[0] for r in runs], **scale)
        if len(runs) == 2:
            (a, _, ha, ra), (b, _, hb, rb) = runs
            head["rows"] = pair(a["pieces"], b["pieces"], a["nq"], b["nq"])
            arrays += [("headdiff", 0, difference(ha, hb, head["rows"])), ("resdiff", 0, difference(ra, rb, head["rows"]))]
    blobs, at = [], 0
    for name, k, t in arrays:
        blobs.append(dict(name=name, run=k, at=at, n=t.numel()))
        at += t.numel()
    head["blobs"] = blobs
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    return b"".join([struct.pack("<I", len(text)), text] + [t.contiguous().numpy().astype("<f4").tobytes() for *_, t in arrays])


def family(L, scale, members):
    """Stimulus mode: one family of questions. Per member, every neuron's peak over the question's pieces and <sep>,
    over its layer's full-brightness level. Sent as answer() does: JSON, then float32 of member, layer, neuron."""
    with LOCK, torch.no_grad():
        infos, peaks = [], []
        for q in members:
            info, arrays, _, _ = scan(L, q)
            infos.append({k: info[k] for k in ("question", "answer")})
            level = torch.tensor(scale["neuron_scale"], device=L.dev)[:, None]
            peaks.append((arrays["mlp"][:info["nq"]].amax(0).clamp(min=0) / level).cpu())
    text = json.dumps(dict(members=infos)).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + torch.stack(peaks).contiguous().numpy().astype("<f4").tobytes()


def calibrate(L):
    """What counts as fully bright, per layer: the level only 1 neuron in 1,000 passes (and 1 head in 100), over the
    real training questions in examples.json. Fixed at the start, so the same brightness means the same number in
    every scan."""
    examples = json.loads((ROOT / "data" / "runs" / "maths-30m" / "examples.json").read_text())
    rows = [[L.index[p] for p in e["pieces"]] for e in examples]
    neurons, heads = [[] for _ in range(L.c.n_layer)], [[] for _ in range(L.c.n_layer)]
    for r in rows:
        t = L.run_ids([r])
        for l in range(L.c.n_layer):
            neurons[l].append(t.mlp[l][0].flatten().cpu())
            heads[l].append(t.head_out(l)[0].norm(dim=-1).flatten().cpu())

    def level(parts, share):
        v = torch.cat(parts)
        return round(float(v.topk(max(1, int(len(v) * share))).values[-1]), 3)
    return dict(neuron_scale=[level(v, .001) for v in neurons], head_scale=[level(v, .01) for v in heads],
                calibrated_on=len(rows))


class Labels:
    """The map's and the circuit's files, read again whenever they change. Missing files are fine."""
    FILES = dict(questions=OUT / "map" / "questions.json", neurons=OUT / "map" / "neurons.json",
                 heads=OUT / "map" / "heads.json", circuit=OUT / "circuit" / "units.json")

    def __init__(self):
        self.seen, self.data, self.lock = {}, {k: {} for k in self.FILES}, threading.Lock()

    def read(self):
        with self.lock:
            for k, path in self.FILES.items():
                stamp = path.stat().st_mtime if path.exists() else 0
                if stamp == self.seen.get(k, 0):
                    continue
                try:
                    raw = json.loads(path.read_text())
                except ValueError:  # being written right now; next time
                    continue
                if k in ("circuit", "questions"):
                    self.data[k] = raw
                else:
                    rows = raw if isinstance(raw, list) else raw.get(k, [])
                    self.data[k] = {(r["layer"], r["index" if k == "neurons" else "head"]): r for r in rows}
                self.seen[k] = stamp
        return self

    def summary(self):
        self.read()
        short = lambda d: {f"{l}.{i}": r.get("note") or r.get("label") or "" for (l, i), r in d.items()}
        return dict(version=json.dumps(sorted(self.seen.items())), neurons=short(self.data["neurons"]),
                    heads=short(self.data["heads"]), circuit=self.data["circuit"])

    def unit(self, kind, layer, index):
        r = dict(self.read().data[kind].get((layer, index), {}))
        if "top_examples" in r:  # {q, pos, act}: q is a row of questions.json, pos the piece in it
            seen = []
            for e in r["top_examples"][:5]:
                try:
                    p = self.data["questions"][e["q"]]["pieces"]
                except (KeyError, IndexError, TypeError):
                    continue
                i = e["pos"]
                if i >= len(p) or p[i] != e.get("piece", p[i]):  # the two files come from different samples
                    r["stale"], seen = True, []
                    break
                seen.append(dict(before=("... " if i > 14 else "") + "".join(p[max(0, i - 14):i]), piece=p[i],
                                 after="".join(p[i + 1:i + 7]), act=e["act"]))
            r["top_examples"] = seen
        return r


def handler(L, scale, labels):
    class H(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            pages = {"/": HERE / "page.html", "/flat": HERE / "flat.html"}
            files = {"/three.min.js": HERE / "three.min.js", "/layout_function.json": OUT / "app" / "layout_function.json",
                     "/layout_structure.json": OUT / "app" / "layout_structure.json"}
            if u.path in pages:
                self.send(pages[u.path].read_bytes(), "text/html; charset=utf-8")
            elif u.path in files and files[u.path].exists():
                self.send(files[u.path].read_bytes(), "text/javascript" if u.path.endswith("js") else "application/json")
            elif u.path == "/api/labels":
                s = labels.summary()
                self.send({"same": True} if q.get("have") == s["version"] else s)
            elif u.path == "/api/unit" and q.get("kind") in ("neurons", "heads"):
                self.send(labels.unit(q["kind"], int(q.get("layer", 0)), int(q.get("index", 0))))
            else:
                self.send({"error": "not here"}, code=404)

        def do_POST(self):
            try:
                ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/api/family":
                    return self.send(family(L, scale, [str(q) for q in ask["members"]][:12]), "application/octet-stream")
                a, b = str(ask.get("a", "")).strip(), str(ask.get("b", "")).strip()
                if not a:
                    raise BadQuestion("Type a question first.")
                self.send(answer(L, scale, a, b), "application/octet-stream")
            except BadQuestion as e:
                self.send({"error": str(e)}, code=400)
            except BrokenPipeError:
                pass
            except Exception as e:
                self.send({"error": f"{type(e).__name__}: {e}"}, code=500)
                raise

        def log_message(self, *a):
            pass
    return H


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8130)
    p.add_argument("--size", default="30m")
    a = p.parse_args()
    L = Lens(a.size)
    scale = dict(calibrate(L), model=f"maths-{a.size}", device=L.dev)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(L, scale, Labels()))
    print(f"maths-{a.size} on {L.dev}. Open http://127.0.0.1:{a.port}   (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
