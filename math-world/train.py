"""Train one size of the ladder (learn-ai experiment 3).

The model reads 512,000,000 questions (the paper's 500,000 batches of 1,024), which is
about 27.5 billion pieces of text (28.6 billion with the <sep> and <end> marks). Each
pass over the 112 million training questions is a fresh shuffle of all three parts
(easy, medium, hard) together, so they are mixed evenly. Questions are packed whole
into windows of 512 pieces; a question that doesn't fit starts the next window, and
the rest of the window is padding, which is not counted and not scored. Every piece
after the first of its question is scored (question pieces and answer pieces; the two
losses are logged apart).

Runs on one CUDA GPU, several with torchrun, Apple MPS, or CPU. Checkpoints every
--ckpt-minutes and when --minutes runs out, and resumes from <out>/ckpt.pt.

  python train.py --size 1m --data data/prepared --out runs/x [--minutes 350] [--max-steps N]
"""
import argparse, json, math, os, pathlib, queue, tempfile, threading, time

if "RANK" in os.environ:
    # Several GPUs: each process compiles for itself, in its own folder, without helper processes. On 2026-12-14 one of
    # four waited for ever on a helper's result while the other three waited for it. Set before torch is imported.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(
        tempfile.gettempdir(), f"torchinductor_{os.environ.get('USER', 'user')}_rank{os.environ['RANK']}"))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as Mo

BUDGET_QUESTIONS = 512_000_000

# Proposed settings per size (for Anurag's review): windows per step on EACH GPU and peak learning rate.
TRAIN = {
    "1m":   dict(batch=128, lr=3e-3),
    "10m":  dict(batch=128, lr=2e-3),
    "30m":  dict(batch=128, lr=1e-3),
    "300m": dict(batch=512, lr=4e-4),
    "3b":   dict(batch=64, lr=1.2e-4),  # per GPU: 256 windows a step on 4
}
WINDOW = 512
AREAS = ["algebra", "arithmetic", "calculus", "comparison", "measurement", "numbers", "polynomials", "probability"]


class Synthetic:
    """Random questions with the real data's lengths roughly (30 to 80 pieces), for speed trials only."""
    def __init__(self, vocab, n=2_000_000, seed=0):
        r = np.random.default_rng(seed)
        lens = r.integers(30, 81, n)
        self.offsets = np.concatenate([[0], np.cumsum(lens)])
        self.tokens = r.integers(3, vocab, int(self.offsets[-1])).astype(np.uint16)
        self.sep = (lens * 0.85).astype(np.int16)
        self.kind = r.integers(0, 56, n).astype(np.uint8)
        self.kinds = [f"{AREAS[i % 8]}__synthetic{i}" for i in range(56)]
        self.area_of_kind = np.array([i % 8 for i in range(56)])
        self.n = n

    def question(self, i):
        return self.tokens[self.offsets[i]:self.offsets[i + 1]]


def read_to_memory(path, dtype=np.uint16, block=1 << 28):
    """A whole file into memory, in blocks read outside Python's lock, so compiling can go on meanwhile."""
    a = np.empty(os.path.getsize(path) // np.dtype(dtype).itemsize, dtype)
    view, at = memoryview(a).cast("B"), 0
    with open(path, "rb", buffering=0) as f:
        while at < len(view):
            n = f.readinto(view[at:at + block])
            if not n:
                raise EOFError(path)
            at += n
    return a


class Split:
    def __init__(self, d, ram=False):
        d = pathlib.Path(d)
        # ram: read all pieces into memory once. Reading questions in shuffled order straight from the file
        # is slow on the cluster's shared disk (each question is a small read at a random place).
        self.tokens = (read_to_memory(d / "tokens.bin") if ram
                       else np.memmap(d / "tokens.bin", dtype=np.uint16, mode="r"))
        self.offsets = np.load(d / "offsets.npy")
        self.sep = np.load(d / "sep.npy")
        self.kind = np.load(d / "kind.npy")
        self.kinds = json.loads((d / "kinds.json").read_text())
        self.area_of_kind = np.array([AREAS.index(k.split("__")[0]) for k in self.kinds])
        self.n = len(self.sep)

    def question(self, i):
        return np.asarray(self.tokens[self.offsets[i]:self.offsets[i + 1]])


def pack(split, order, start, batch, rank=0, world=1):
    """From position `start` in `order`, fill batch*world windows; this rank keeps its share.
    Returns arrays and the new position."""
    T = WINDOW
    lens = split.offsets[order[start:start + batch * world * 20] + 1] - split.offsets[order[start:start + batch * world * 20]]
    windows, cur, used, j = [], [], 0, 0
    while len(windows) < batch * world:
        if j >= len(lens):
            break
        L = int(lens[j])
        if used + L > T:
            windows.append(cur); cur, used = [], 0
            continue
        cur.append(start + j); used += L; j += 1
    if cur and len(windows) < batch * world:  # the look-ahead ran out with a window part-filled: keep it,
        windows.append(cur)                    # or its questions are counted as read but never placed
    mine = windows[rank * batch:(rank + 1) * batch]
    x = np.zeros((batch, T), np.int64)
    y = np.full((batch, T), -1, np.int64)
    doc = np.zeros((batch, T), np.int64)
    part = np.zeros((batch, T), np.int8)      # 0 pad, 1 question piece target, 2 answer piece target
    area = np.full((batch, T), -1, np.int64)
    nq = 0
    for b, w in enumerate(mine):
        p = 0
        for k, oi in enumerate(w):
            qi = order[oi]
            t = split.question(qi)
            L = len(t)
            x[b, p:p + L] = t
            y[b, p:p + L - 1] = t[1:]
            doc[b, p:p + L] = k + 1
            s = int(split.sep[qi])
            part[b, p:p + s] = 1          # predicting question pieces 2..s and <sep>
            part[b, p + s:p + L - 1] = 2  # predicting answer pieces and <end>
            area[b, p:p + L - 1] = split.area_of_kind[split.kind[qi]]
            p += L
            nq += 1
        doc[b, p:] = 1000 + np.arange(T - p)  # each pad piece sees only itself
    return dict(x=x, y=y, doc=doc, part=part, area=area, questions=nq), start + j


def batches(split, seed, epoch, pos, batch, rank, world):
    while True:
        order = np.random.default_rng(seed + epoch).permutation(split.n)
        while pos < split.n - batch * world * 20:
            b, new = pack(split, order, pos, batch, rank, world)
            yield b, epoch, new
            pos = new
        epoch, pos = epoch + 1, 0


def prefetch(gen, n=8):
    """The generator's items, prepared ahead in a thread. Its end and its errors are passed on, so a fault
    in the data stops the run instead of leaving the GPU waiting."""
    q = queue.Queue(n)

    def work():
        try:
            for item in gen:
                q.put((item, None, False))
            q.put((None, None, True))
        except BaseException as e:
            q.put((None, e, True))
    threading.Thread(target=work, daemon=True).start()
    while True:
        item, err, end = q.get()
        if err is not None:
            raise err
        if end:
            return
        yield item


def on_cpu(x):
    """A copy of a (nested) state in ordinary memory, unaffected by later steps."""
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: on_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(on_cpu(v) for v in x)
    return x


class Saver:
    """Writes checkpoints in a thread: training stops only while the state is copied off the GPU."""
    def __init__(self, path):
        self.path, self.thread, self.error = str(path), None, None

    def _write(self, s):
        try:
            torch.save(s, self.path + ".tmp")
            os.replace(self.path + ".tmp", self.path)
        except BaseException as e:
            self.error = e

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            raise self.error

    def save(self, s):
        self.wait()
        self.thread = threading.Thread(target=self._write, args=(on_cpu(s),))
        self.thread.start()


def lr_at(frac, peak, warm=0.01):
    if frac < warm:
        return peak * frac / warm
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))


class Watchdog:
    """Ends the process when no step has finished for `limit` seconds, so that a hang frees the GPUs instead of
    holding them idle. The job can then be resumed from the last checkpoint."""
    def __init__(self, limit):
        self.limit, self.last, self.on = limit, time.time(), True
        threading.Thread(target=self._watch, daemon=True).start()

    def step(self, limit=None):
        self.last, self.limit = time.time(), limit or self.limit

    def _watch(self):
        while self.on:
            if time.time() - self.last > self.limit:
                import faulthandler, sys
                print(f"no step finished for {self.limit:.0f} s: stopping", file=sys.stderr, flush=True)
                faulthandler.dump_traceback()  # where each thread was waiting
                os._exit(3)
            time.sleep(1)


def launch_if_needed():
    """labbook starts one process; with --gpus N > 1 this process becomes torchrun for N workers."""
    import sys
    if "RANK" in os.environ or "--gpus" not in sys.argv:
        return
    n = int(sys.argv[sys.argv.index("--gpus") + 1])
    if n > 1:
        from torch.distributed.run import main as torchrun
        torchrun(["--standalone", f"--nproc_per_node={n}", __file__] + sys.argv[1:])
        sys.exit(0)


def main():
    launch_if_needed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--size", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--ckpt-minutes", type=float, default=60)
    ap.add_argument("--keep-hours", type=float, default=0, help="also keep an older checkpoint, ckpt-keep.pt, renewed this often (0: no)")
    ap.add_argument("--final-ckpt", type=int, default=1, help="0: no checkpoint when the budget is done, only final.pt (trials)")
    ap.add_argument("--warm", type=float, default=0.01, help="share of the budget over which the learning rate rises")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--attention", default="flex", choices=["flex", "dense"], help="same walls, two ways to compute (speed_test.py)")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--budget", type=int, default=BUDGET_QUESTIONS)
    ap.add_argument("--micro", type=int, default=0, help="windows per forward pass (gradient accumulation); 0 = whole batch")
    ap.add_argument("--synthetic", type=int, default=0, help="random pieces, for speed trials")
    ap.add_argument("--snapshots", type=int, default=0, help="record the training picture's snapshots (snapshots.py)")
    ap.add_argument("--n-snapshots", type=int, default=100)
    ap.add_argument("--weight-snapshots", type=int, default=-1,
                    help="save every weight at every snapshot for the loss surface (1/0; default: only under 50M parameters)")
    ap.add_argument("--ram", type=int, default=1, help="read the training pieces into memory (12.5 GB per process)")
    ap.add_argument("--stall-seconds", type=float, default=300, help="stop if no step finishes for this long")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--commit", default="")
    a = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "cuda":
        dev = f"cuda:{torch.cuda.current_device()}"
        torch.backends.cuda.matmul.allow_tf32 = True
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    main_rank = rank == 0
    t_start = time.time()
    # Startup is watched too: compiling and loading took 80 to 110 s at 3B. Reading a 36 GB checkpoint needs longer.
    dog = Watchdog(900 if (out / "ckpt.pt").exists() else min(240, a.stall_seconds))

    cfg = dict(TRAIN[a.size])
    if a.batch: cfg["batch"] = a.batch
    if a.lr: cfg["lr"] = a.lr
    menu = json.loads(pathlib.Path(__file__).with_name("menu.json").read_text())
    pieces = menu["pieces"]
    c = Mo.Config(vocab=len(pieces), window=WINDOW, **Mo.SIZES[a.size])
    loaded = {}

    def load_data():
        try:
            loaded["train"] = Synthetic(len(pieces)) if a.synthetic else Split(pathlib.Path(a.data) / "train", ram=bool(a.ram))
        except BaseException as e:
            loaded["error"] = e
    loader = threading.Thread(target=load_data, daemon=True)
    loader.start()  # the data is read while the model is built and compiled
    torch.manual_seed(a.seed)
    if a.size == "3b" and dev.startswith("cuda"):  # 3 billion random numbers are made on the GPU, not by each process on the CPU
        with torch.device(dev):
            net = Mo.GPT(c)
    else:
        net = Mo.GPT(c).to(dev)
    decay = [p for n, p in net.named_parameters() if p.dim() == 2 and "embed" not in n]
    other = [p for n, p in net.named_parameters() if not (p.dim() == 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, fused=dev.startswith("cuda"))
    state = dict(step=0, questions=0, pieces=0, epoch=0, pos=0)
    fwd = torch.compile(net, mode=a.compile_mode) if (a.compile and dev.startswith("cuda")) else net
    use_flex = dev.startswith("cuda") and a.attention == "flex"
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False)

    if ddp:
        # The slopes live in the buffers the GPUs exchange, not beside them: 12 GB less per GPU at 3B. That holds only
        # if they are zeroed in place (see zero() below): after set_to_none, the passes before the exchange would
        # gather their slopes in new tensors beside the buffers (the 3B trial of 2026-12-14 ran out of memory so).
        fwd = torch.nn.parallel.DistributedDataParallel(fwd, device_ids=[torch.cuda.current_device()], gradient_as_bucket_view=True)

    def zero():
        opt.zero_grad(set_to_none=not ddp)

    if ddp or (a.compile and dev.startswith("cuda")):
        # Compile on made-up questions while the data loads. With several GPUs, three times: they lay out their
        # exchange buffers anew at the second pass, which has to happen before the optimizer's tables fill the memory, and
        # for a moment holds 12 GB more at 3B. The third pass is like every later one, so the memory is read from that.
        wb, _ = pack(Synthetic(len(pieces), n=20_000), np.arange(20_000), 0, a.micro or cfg["batch"])
        for _ in range(3 if ddp else 1):
            opt.zero_grad(set_to_none=True)
            if dev.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
            wmask = Mo.doc_mask(torch.from_numpy(wb["doc"]).to(dev), use_flex)
            with amp:
                ws = fwd(torch.from_numpy(wb["x"]).to(dev), wmask)
            F.cross_entropy(ws.float().view(-1, ws.shape[-1]), torch.from_numpy(wb["y"]).to(dev).view(-1), ignore_index=-1).backward()
            del ws, wmask
        zero()
        if dev.startswith("cuda"):  # will it fit once the optimizer's two tables are there? if not, stop here
            size = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            need = torch.cuda.max_memory_allocated() + 2 * sum(p.numel() * p.element_size() for p in net.parameters())
            if main_rank: print(f"memory: needs about {need / 2**30:.1f} of {size / 2**30:.1f} GiB", flush=True)
            if need > 0.93 * size:  # say so now, not after the first step; a new size here would mean compiling again
                raise RuntimeError(f"{a.micro or cfg['batch']} windows per pass would not fit safely: lower MICRO")
        if main_rank: print(f"compiled at {time.time() - t_start:.0f} s", flush=True)
    ck = out / "ckpt.pt"
    if ck.exists():
        # read from the file piece by piece, and let go: a second copy of the weights on the GPU would not fit at 3B
        s = torch.load(str(ck), map_location="cpu", weights_only=False, mmap=True)
        net.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); state = s["state"]
        del s
        if main_rank: print("resumed", state, flush=True)
    loader.join()
    if "error" in loaded:
        raise loaded["error"]
    train = loaded["train"]
    if main_rank: print(f"data ready at {time.time() - t_start:.0f} s", flush=True)
    if main_rank and not a.synthetic and not (out / "examples.json").exists():  # 10 examples of what the model is shown and trained to give
        ex = []
        order = np.random.default_rng(a.seed).permutation(train.n)[:10]
        for qi in order:
            t = train.question(int(qi)); s = int(train.sep[qi])
            ex.append({"index": int(qi), "kind": train.kinds[train.kind[qi]],
                       "shown": "".join(pieces[i] for i in t[:s + 1]),
                       "trained_to_give": "".join(pieces[i] for i in t[s + 1:]),
                       "pieces": [pieces[i] for i in t]})
        (out / "examples.json").write_text(json.dumps(ex, indent=1))
        (out / "config.json").write_text(json.dumps(dict(size=a.size, shape=Mo.SIZES[a.size], params=net.params(),
                                                         window=WINDOW, budget_questions=a.budget, seed=a.seed,
                                                         world=world, warm=a.warm, **cfg), indent=1))

    rec_ = None
    if a.snapshots and main_rank:
        import snapshots as Sn
        probe_order = np.random.default_rng(a.seed).permutation(train.n)
        qps, p = [], 0
        for _ in range(20):
            bb, p = pack(train, probe_order, p, cfg["batch"] * world)
            qps.append(bb["questions"])
        total_steps = int(math.ceil(a.budget / np.mean(qps)))
        save_w = a.weight_snapshots if a.weight_snapshots >= 0 else int(net.params()["total"] < 50_000_000)
        rec_ = Sn.Recorder(net, pieces, a.data, out, total_steps, dev, a.run_id or out.name, a.commit or "local", n_snapshots=a.n_snapshots,
                           save_weights=bool(save_w))
        if (rec_.out / "curve.json").exists():
            rec_.curve = json.loads((rec_.out / "curve.json").read_text())
        rec_.write_model_yaml(f"maths-{a.size}")
        rec_.write_run_yaml(dict(expected_steps=total_steps, budget_questions=a.budget, batch_windows=cfg["batch"] * world))

        def eval_fn(model_, sets):
            import evaluate as Ev
            model_.eval()
            res = {}
            for name, idx in sets.items():
                sp = rec_.inter if name == "interpolate" else rec_.extra
                L = Ev.losses(model_, sp, idx, dev)  # accuracy from one pass (see losses); final scoring uses greedy
                acc = L[:, 4]
                ar = sp.area_of_kind[sp.kind[idx]]
                res[name] = {AREAS[w]: dict(accuracy=round(float(acc[ar == w].mean()), 4),
                                            answer_loss=round(float(L[ar == w, 2].sum() / L[ar == w, 3].sum()), 4),
                                            question_loss=round(float(L[ar == w, 0].sum() / L[ar == w, 1].sum()), 4))
                             for w in np.unique(ar)}
            model_.train()
            return res

    gen = prefetch(batches(train, a.seed, state["epoch"], state["pos"], cfg["batch"], rank, world))
    log = open(out / "train_log.jsonl", "a") if main_rank else None
    last_ck, t0, p0 = time.time(), time.time(), 0

    saver = Saver(ck)
    last_keep, bad = time.time(), 0

    def save():
        if main_rank:
            t = time.time()
            saver.save({"model": net.state_dict(), "opt": opt.state_dict(), "state": state, "config": c.__dict__})
            print(f"checkpoint at step {state['step']}: training paused {time.time() - t:.1f} s", flush=True)

    dog.step(min(120, a.stall_seconds))  # the first step: everything is compiled already
    while state["questions"] < a.budget:
        snap = rec_ is not None and state["step"] in rec_.steps and not (rec_.out / "snapshots" / f"{state['step']}.json").exists()
        if snap:
            rec_.analyse(state["step"], net, state["pieces"], eval_fn)
        b, epoch, pos = next(gen)
        frac = state["questions"] / a.budget
        for g in opt.param_groups:
            g["lr"] = lr_at(frac, cfg["lr"], a.warm)
        B = b["x"].shape[0]
        micro = a.micro or B
        y_all = torch.from_numpy(b["y"]).to(dev)
        n_scored = (y_all >= 0).sum()
        zero()
        all_losses, loss_sum = [], 0.0
        for m0 in range(0, B, micro):
            sl = slice(m0, m0 + micro)
            x = torch.from_numpy(b["x"][sl]).to(dev, non_blocking=True)
            y = y_all[sl]
            mask = Mo.doc_mask(torch.from_numpy(b["doc"][sl]).to(dev), use_flex)
            sync = (m0 + micro >= B) or not ddp
            ctx = fwd.no_sync() if (ddp and not sync) else torch.enable_grad()
            with ctx:
                with amp:
                    scores = fwd(x, mask)
                l = F.cross_entropy(scores.float().view(-1, scores.shape[-1]), y.reshape(-1), ignore_index=-1, reduction="none")
                (l.sum() / n_scored).backward()
            all_losses.append(l.detach()); loss_sum += l.detach().sum()
        losses = torch.cat(all_losses)
        loss = loss_sum / n_scored
        if snap:
            grads = {n_: p_.grad.detach().float().norm().item() for n_, p_ in net.named_parameters() if p_.grad is not None}
            before = {n_: p_.detach().float().clone() for n_, p_ in net.named_parameters()}
        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        # a step with a broken slope is skipped (every GPU has the same slopes, so they agree); ten in a row stop the
        # run, with the last good checkpoint untouched
        if math.isfinite(float(gnorm)):
            opt.step()
            bad = 0
        else:
            bad += 1
            if main_rank: print(f"step {state['step']}: slope not finite, step skipped ({bad} in a row)", flush=True)
            if bad >= 10:
                saver.wait()
                raise RuntimeError("ten steps in a row without a finite slope")
        if snap:
            rec_.tables(net, grads, before, min(1.0, 1.0 / max(float(gnorm), 1e-12)))
        nq = torch.tensor(b["questions"], device=dev)
        npieces = torch.tensor(int((b["doc"] < 1000).sum()), device=dev)
        if ddp:
            dist.all_reduce(nq); dist.all_reduce(npieces)
        state["step"] += 1; state["questions"] += int(nq); state["pieces"] += int(npieces)
        state["epoch"], state["pos"] = epoch, pos
        dog.step(a.stall_seconds)
        if main_rank and dev.startswith("cuda") and state["step"] in (2, 50):
            print(f"GPU memory at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB in use, "
                  f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB held", flush=True)
        if main_rank and (state["step"] % 100 == 0 or state["step"] <= 10):
            part = torch.from_numpy(b["part"]).to(dev).view(-1)
            area = torch.from_numpy(b["area"]).to(dev).view(-1)
            l = losses.detach()
            rec = dict(step=state["step"], questions=state["questions"], pieces=state["pieces"],
                       loss=loss.item(), q_loss=l[part == 1].mean().item(), a_loss=l[part == 2].mean().item(),
                       lr=opt.param_groups[0]["lr"], gnorm=float(gnorm),
                       a_loss_by_area={AREAS[i]: l[(part == 2) & (area == i)].mean().item()
                                       for i in range(8) if ((part == 2) & (area == i)).any()},
                       pieces_per_s=(state["pieces"] - p0) / (time.time() - t0),
                       minutes=(time.time() - t_start) / 60)
            t0, p0 = time.time(), state["pieces"]
            log.write(json.dumps(rec) + "\n"); log.flush()
            if rec_ is not None and state["step"] % 100 == 0:
                rec_.log_train(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "a_loss_by_area"}), flush=True)
        if time.time() - last_ck > a.ckpt_minutes * 60:
            if main_rank and a.keep_hours and time.time() - last_keep > a.keep_hours * 3600 and ck.exists():
                saver.wait()  # ckpt.pt is whole; a second name for it keeps it when the next one takes its place
                keep = out / "ckpt-keep.pt"
                keep.unlink(missing_ok=True)
                os.link(ck, keep)
                last_keep = time.time()
            save(); last_ck = time.time()
        if (time.time() - t_start) / 60 > a.minutes or (a.max_steps and state["step"] >= a.max_steps):
            break
    dog.on = False
    done = state["questions"] >= a.budget
    if a.final_ckpt or not done:
        save()
    if main_rank:
        if done:
            torch.save({"model": net.state_dict(), "config": c.__dict__, "state": state}, out / "final.pt")
            if rec_ is not None:
                # the end of training always gets a snapshot: the step count was estimated from the budget, so the
                # last scheduled step can fall short of the real last step (1M: 468,243 against 468,315)
                if not (rec_.out / "snapshots" / f"{state['step']}.json").exists():
                    rec_.steps.add(state["step"])  # so run.yaml's snapshot_steps lists it
                    rec_.analyse(state["step"], net, state["pieces"], eval_fn)  # the end of training
                    rec_.no_update(net)
                summary = rec_.finish(net)
                rec_.write_run_yaml(dict(expected_steps=total_steps, steps=state["step"], pieces_read=state["pieces"],
                                         questions_read=state["questions"], budget_questions=a.budget,
                                         batch_windows=cfg["batch"] * world, snapshot_summary=summary))
                (out / "picture_summary.json").write_text(json.dumps(summary, indent=1, default=str))
                print("snapshots", json.dumps(summary, default=str)[:500], flush=True)
        (out / "state.json").write_text(json.dumps(dict(state, done=done), indent=1))
        print("stopped", state, "done" if done else "to resume", flush=True)
    saver.wait()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
