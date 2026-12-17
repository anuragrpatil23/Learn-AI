"""Train a tended run from start to end in one job, taking instructions while it runs (learn-ai experiment 8).

  python tend/live.py --run DIR --data PREPARED [--rule worst-quarter] [--every 30000] [--minutes M]

Every --every steps training saves a snapshot, snaps/<step>/, and goes on without waiting for anyone:
  weights.pt, measure.json, replies.json, map.json (measure.py); resume.pt, the optimizer's tables, in the newest 4 only.
  `done` is written last, so a folder that has it is whole.

Instructions are files in <run>/instructions/, 001.json, 002.json, ... (tell.py writes them). The job looks every 10
steps, under a second, and follows the next one. What it sets holds until it is changed. by, saw and why are required:
  by, saw, concluded, why   who, what it saw, what it made of it, and why this: copied into log.md
  mix        {"numbers__is_prime": 2, "algebra__linear_1d|hard": 0.5, "pool:tight": 0.02} (mix.py). Replaces the whole
             mix; {} is the even shuffle
  lr         multiplies experiment 3's schedule, which follows the pieces read; 0 to 10
  train      ["blocks.3."]: only tensors whose names start so are trained; null for all
  add_pools  ["tight"]: pools/<name>.npz, made with pools.py
  edit       a file in <run>/edits/. x.pt: {"add": {tensor: change}, "set": {tensor: values}}. x.py: a function
             edit(weights, lens) returning the same, worked out on the weights as they are at that moment, since they
             have moved since the snapshot. The weights just before and after are kept in edits/.
  rollback   the step of one of the newest 4 snapshots: weights and optimizer go back to it. What was read since then
             still counts as read, and the data goes on from where it is.
An instruction with a mistake in it changes nothing; log.md says what was wrong.

--rule worst-quarter is arm 3: the job writes the instruction itself at each snapshot, by rule() below.
"""
import argparse, collections, contextlib, json, os, pathlib, signal, sys, threading, time

T0 = time.time()
# The GPU does the work. Left alone, torch's own CPU threads spin between small copies and crowd out the training thread.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tend")); sys.path.insert(0, str(ROOT / "interp"))

import numpy as np                # noqa: E402
import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402

import feed                       # noqa: E402
import hooks                      # noqa: E402,F401  loaded now, so the files can change while a run is on
import measure                    # noqa: E402
import model as Mo                # noqa: E402
import train as T                 # noqa: E402
from tell import tell            # noqa: E402

KEEP = 4
PIECES = 28_570_000_000  # what experiment 3's 30M read, marks included
FIELDS = {"by", "saw", "concluded", "why", "mix", "lr", "train", "add_pools", "edit", "rollback"}


class TooSlow(Exception):
    pass


@contextlib.contextmanager
def within(seconds):
    def stop(*_):
        raise TooSlow(f"took over {seconds} s")
    old = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def function(path, name):
    space = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), space)
    if not callable(space.get(name)):
        raise ValueError(f"{path.name} has no function {name}")
    return space[name]


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def worst_quarter(measured):
    """Arm 3, a fixed rule with no reasoning. The quarter of the kinds with the lowest accuracy on the held-out probes
    now (14 of 56) are read three times as often as in an even shuffle, until the next snapshot. Pools count as kinds
    too: one among the worst quarter gets an average kind's share, and otherwise none. Ties go by name."""
    score = {k: v["accuracy"] for k, v in measured["by_kind"].items()}
    kinds = len(score)
    score.update({k: v["accuracy"] for k, v in measured["pools"].items()})
    worst = sorted(score, key=lambda k: (score[k], k))[:len(score) // 4]
    return dict(by="rule", saw=", ".join(f"{k} {score[k]:.3f}" for k in worst), why="the worst quarter now",
                mix={k: round(1 / kinds, 4) if k.startswith("pool:") else 3 for k in worst})


class Tending:
    """What the run has been told. `keep` is the part that survives a restart."""
    def __init__(self, run, net, opt, feeder, dev, keep):
        self.run, self.net, self.opt, self.feeder, self.mx, self.dev, self.keep = run, net, opt, feeder, feeder.cells, dev, keep
        self.again = {}  # after a restart: the steps at which instructions were followed the first time
        for name in keep["pools"]:
            feeder.add_pool(run / "pools" / f"{name}.npz")
        feeder.set_shares(self.mx.shares(keep["mix"]))

    def work_out(self, path):
        """An edit's new tensors, checked before any weight changes."""
        own = dict(self.net.named_parameters())
        if path.suffix == ".py":
            self.net.eval()
            try:
                with within(60), torch.no_grad():
                    given = function(path, "edit")({n: p.detach().clone() for n, p in own.items()}, measure.live_lens(self.net, self.dev))
            finally:
                self.net.train()
        else:
            given = torch.load(path, map_location="cpu", weights_only=True)
        if set(given) - {"add", "set"} or not any(given.values()):
            raise ValueError("an edit is {'add': {...}, 'set': {...}}")
        new = {}
        for how in ("set", "add"):
            for name, v in given.get(how, {}).items():
                if name not in own:
                    raise ValueError(f"no tensor called {name}")
                if tuple(v.shape) != tuple(own[name].shape) or not torch.isfinite(v).all():
                    raise ValueError(f"{name}: wrong shape, or values that are not finite")
                v = v.to(own[name])
                new[name] = v if how == "set" else new.get(name, own[name].detach()) + v
        return new

    def put(self, new, n):
        own, done = dict(self.net.named_parameters()), {}
        torch.save(T.on_cpu(self.net.state_dict()), self.run / "edits" / f"{n:03d}-before.pt")
        with torch.no_grad():
            for name, v in new.items():
                gap = v - own[name]
                done[name] = dict(moved=float(gap.norm()), size=float(own[name].norm()), values_changed=int((gap != 0).sum()))
                own[name].copy_(v)
        torch.save(T.on_cpu(self.net.state_dict()), self.run / "edits" / f"{n:03d}-after.pt")
        return done

    def next_instruction(self, where):
        """Follows the next instruction, if its file is there. Everything is checked before anything is changed."""
        n = self.keep["instructions"] + 1
        f = self.run / "instructions" / f"{n:03d}.json"
        if where["step"] < self.again.get(n, 0) or not f.exists():
            return False
        self.keep["instructions"] = n
        append(self.run / "followed.jsonl", dict(instruction=n, step=where["step"]))
        ins, result = {}, dict(ok=True, waited_s=round(time.time() - f.stat().st_mtime, 1))
        try:
            ins = json.loads(f.read_text())
            if set(ins) - FIELDS or not all(ins.get(k) for k in ("by", "saw", "why")):
                raise ValueError(f"needs by, saw and why, and may hold only {sorted(FIELDS)}")
            lr, only = float(ins.get("lr", self.keep["lr"])), ins.get("train", self.keep["train"])
            if not 0 <= lr <= 10:
                raise ValueError("lr multiplies the schedule: 0 to 10")
            if only is not None and not any(name.startswith(tuple(only)) for name, _ in self.net.named_parameters()):
                raise ValueError(f"no tensor's name starts with any of {only}")
            for name in ins.get("add_pools", []):  # a pool does nothing until a mix names it
                self.feeder.add_pool(self.run / "pools" / f"{name}.npz")
                self.keep["pools"] = sorted({*self.keep["pools"], name})
            shares = self.mx.shares(ins.get("mix", self.keep["mix"]))
            back = None
            if ins.get("rollback") is not None:
                d = self.run / "snaps" / f"{int(ins['rollback']):07d}"
                if not (d / "done").exists() or not (d / "resume.pt").exists():
                    raise ValueError(f"no whole snapshot to go back to at step {ins['rollback']}; only the newest {KEEP} can be")
                if ins.get("edit"):
                    raise ValueError("a rollback and an edit go in two instructions")
                back = torch.load(d / "weights.pt", map_location="cpu", weights_only=False)["model"], torch.load(d / "resume.pt", map_location="cpu", weights_only=False)
            new = self.work_out(self.run / "edits" / ins["edit"]) if ins.get("edit") else None
            self.keep.update(lr=lr, train=only, mix=ins.get("mix", self.keep["mix"]))
            self.feeder.set_shares(shares)  # up to 8 batches already made come first
            if back:
                self.net.load_state_dict(back[0]); self.opt.load_state_dict(back[1])
            if new:
                result["edited"] = self.put(new, n)
        except Exception as e:
            result = dict(ok=False, error=f"{type(e).__name__}: {e}")
        append(self.run / "applied.jsonl", dict(**where, instruction=n, by=ins.get("by"), **result))
        self.log(n, ins, where, result)
        print("instruction", n, json.dumps(result)[:400], flush=True)
        return True

    def log(self, n, ins, where, result):
        practice = {k: ins[k] for k in ("mix", "lr", "train", "add_pools", "rollback") if k in ins}
        channel = " and ".join((["practice"] if practice else []) + (["insight"] if ins.get("edit") else [])) or "none, a note"
        did = "; ".join(([json.dumps(practice)] if practice else []) + ([f"edit {ins['edit']}"] if ins.get("edit") else [])) or "nothing"
        lines = [f"\n## {n:03d}, at step {where['step']:,} ({where['share']:.1%} of the run)\n",
                 f"- **Saw:** {ins.get('saw', '')}", f"- **Concluded:** {ins.get('concluded', '')}", f"- **Did:** {did}",
                 f"- **Channel:** {channel}", f"- **Why:** {ins.get('why', '')}", f"- **By:** {ins.get('by', '')}"]
        for name, e in result.get("edited", {}).items():
            lines.append(f"- **Edited:** {name}, {e['values_changed']:,} values, moved {e['moved']:.4g} of its length {e['size']:.4g}")
        if not result["ok"]:
            lines.append(f"- **Not applied, nothing changed:** {result['error']}")
        with open(self.run / "log.md", "a") as f:
            f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pieces", type=int, default=PIECES, help="the whole run's pieces; the learning rate follows them")
    ap.add_argument("--size", default="30m")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--warm", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ram", type=int, default=1)
    ap.add_argument("--every", type=int, default=30_000, help="steps between snapshots")
    ap.add_argument("--rule", default="", choices=["", "worst-quarter"])
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--minutes", type=float, default=1e9, help="stop here with a checkpoint (trials)")
    ap.add_argument("--bench", type=int, default=0, help="checks only: after everything is saved, this many steps on one batch that stays on the GPU")
    ap.add_argument("--start", default="", help="a weights file to begin from (trials only)")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    for d in ("instructions", "pools", "edits", "snaps"):
        (run / d).mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    cuda = dev == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    cfg = dict(T.TRAIN[a.size])
    B = a.batch or cfg["batch"]
    settings = dict(size=a.size, batch=B, pieces=a.pieces, seed=a.seed, warm=a.warm, peak_lr=cfg["lr"], every=a.every, rule=a.rule, start=a.start)
    f = run / "run.json"
    if not f.exists():
        f.write_text(json.dumps(settings, indent=1))
    elif json.loads(f.read_text()) != settings:
        raise SystemExit(f"{f} was started with other settings: {f.read_text()}")

    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print(f"{cores} cores, {torch.get_num_threads()} torch threads, torch {torch.__version__}", flush=True)
    feeder = feed.Feeder(a.data, B, a.seed, bool(a.ram))  # reads the text while the model is built and compiled
    dog = T.Watchdog(400)

    pieces = json.loads((ROOT / "menu.json").read_text())["pieces"]
    c = Mo.Config(vocab=len(pieces), window=T.WINDOW, **Mo.SIZES[a.size])
    torch.manual_seed(a.seed)  # the same starting weights as experiment 3
    net = Mo.GPT(c).to(dev)
    decay = [p for n, p in net.named_parameters() if p.dim() == 2 and "embed" not in n]
    other = [p for n, p in net.named_parameters() if not (p.dim() == 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, fused=cuda)
    state = dict(step=0, questions=0, pieces=0, pool_questions=0, data={}, questions_by_kind={},
                 keep=dict(instructions=0, mix={}, lr=1.0, train=None, pools=[]))
    ck, again = run / "ckpt.pt", {}
    if ck.exists():
        s = torch.load(str(ck), map_location="cpu", weights_only=False)
        net.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); state = s["state"]
        del s
        if (run / "followed.jsonl").exists():  # never trimmed, so a second restart still knows the steps
            for x in map(json.loads, (run / "followed.jsonl").read_text().splitlines()):
                again.setdefault(x["instruction"], x["step"])
        # what was written after this checkpoint belongs to steps that will be made again
        for name in ("applied.jsonl", "train_log.jsonl"):
            if (run / name).exists():
                rows = [r for r in (run / name).read_text().splitlines() if json.loads(r)["step"] <= state["step"]]
                (run / name).write_text("".join(r + "\n" for r in rows))
        with open(run / "log.md", "a") as f:
            f.write(f"\n(The job was started again from step {state['step']:,}; instructions after {state['keep']['instructions']:03d} are followed again at their steps.)\n")
    elif a.start:
        net.load_state_dict(torch.load(a.start, map_location="cpu", weights_only=False)["model"])

    fwd = torch.compile(net) if cuda else net
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else torch.autocast("cpu", enabled=False)

    # The GPU is never waited for inside a step, so the next step is lined up before it needs it. Batches go through
    # pinned memory, because a copy from ordinary memory waits for all of the GPU's work. 6 sets: 4 can be in use.
    pinned = [{k: torch.empty((B, T.WINDOW), dtype=d, pin_memory=True) for k, d in feed.TENSORS.items()} for _ in range(6)] if cuda else []

    def to_gpu(b, n):
        if not cuda:
            return {k: torch.from_numpy(b[k].copy()).to(dev) for k in feed.TENSORS}
        for k, v in pinned[n % 6].items():
            v.copy_(torch.from_numpy(b[k]))
        return {k: v.to(dev, non_blocking=True) for k, v in pinned[n % 6].items()}

    def loss_of(t):
        mask, y = Mo.doc_mask(t["doc"], cuda), t["y"]
        with amp:
            scores = fwd(t["x"], mask)
        l = F.cross_entropy(scores.float().view(-1, scores.shape[-1]), y.view(-1), ignore_index=-1, reduction="none")
        return l, l.sum() / (y >= 0).sum()

    if cuda:  # compile on made-up questions while the data loads
        wb, _ = T.pack(T.Synthetic(len(pieces), n=20_000), np.arange(20_000), 0, B)
        loss_of({k: torch.from_numpy(wb[k]).to(dev) for k in ("x", "y", "doc")})[1].backward()
        opt.zero_grad(set_to_none=True)
    t_compiled = time.time() - T0
    keep = state["keep"]
    probes = feeder.ready(state["data"])
    mx = feeder.cells
    meter, tend = measure.Measure(mx, probes, dev), Tending(run, net, opt, feeder, dev, keep)
    tend.again = again
    saver = T.Saver(ck)
    names, K = list(net.named_parameters()), len(mx.kinds)
    by_kind, sums = np.zeros(K, np.int64), torch.zeros(2, K, device=dev)
    t_start, t0, p0, last_ck, bad, snap_s, writers = time.time(), time.time(), state["pieces"], time.time(), torch.zeros((), device=dev), 0.0, []
    ahead, parts, marks = collections.deque(), collections.Counter(), []
    print(f"from {state['pieces']:,} pieces; compiled {t_compiled:.0f} s, ready {time.time() - T0:.0f} s", flush=True)

    def where():
        return dict(step=state["step"], pieces=state["pieces"], share=round(state["pieces"] / a.pieces, 5))

    def snapshot():
        """Training stops only while the GPU measures and the state is copied off it; a thread writes the files."""
        nonlocal snap_s
        t, d = time.time(), run / "snaps" / f"{state['step']:07d}"
        d.mkdir(parents=True, exist_ok=True)
        weights, tables, at = T.on_cpu(net.state_dict()), T.on_cpu(opt.state_dict()), where()
        net.eval()
        measured = dict(**at, **meter.quick(net))
        meter.full(net, d)
        net.train()
        (d / "measure.json").write_text(json.dumps(measured, indent=1))
        if a.rule:
            tell(run, **worst_quarter(measured))

        def write():
            torch.save({"model": weights, "config": c.__dict__, "state": at}, d / "weights.pt")
            torch.save(tables, d / "resume.pt")
            (d / "done").write_text(json.dumps(at))
            for old in sorted((run / "snaps").glob("*/resume.pt"))[:-KEEP]:
                old.unlink()
        for w in writers: w.join()
        writers[:] = [threading.Thread(target=write)]
        writers[0].start()
        snap_s += time.time() - t
        print(f"snapshot at step {at['step']:,}: training paused {time.time() - t:.1f} s; accuracy {measured['all_kinds']['accuracy']}", flush=True)

    def checkpoint():
        state["questions_by_kind"] = {n: state["questions_by_kind"].get(n, 0) + int(v) for n, v in zip(mx.kinds, by_kind)}
        by_kind[:] = 0
        s = json.loads(json.dumps(state))
        saver.save({"model": net.state_dict(), "opt": opt.state_dict(), "state": s, "config": c.__dict__})

    while state["pieces"] < a.pieces:
        share = state["pieces"] / a.pieces
        if state["step"] and state["step"] % a.every == 0 and not (run / "snaps" / f"{state['step']:07d}" / "done").exists():
            dog.step(600)
            snapshot()
            dog.step(200)
        if state["step"] % 10 == 0 and tend.next_instruction(where()):
            dog.step(200)
        clock = [("data", time.perf_counter())]  # where the training thread's time goes, part by part
        b = feeder.next()
        clock.append(("copy", time.perf_counter()))
        on = to_gpu(b, state["step"])
        feeder.done_with(b)
        if cuda:
            began = torch.cuda.Event(enable_timing=True); began.record()
            torch.cuda.set_sync_debug_mode("warn" if 30 <= state["step"] < 33 else "default")  # names any hidden wait in job.err
        clock.append(("forward", time.perf_counter()))
        lr = T.lr_at(share, cfg["lr"], a.warm) * keep["lr"]
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        l, loss = loss_of(on)
        clock.append(("backward", time.perf_counter()))
        loss.backward()
        clock.append(("slope", time.perf_counter()))
        if keep["train"] is not None:  # the others keep still; leaving them in the graph avoids compiling anew
            for n, p in names:
                if not n.startswith(tuple(keep["train"])):
                    p.grad = None
        gnorm = torch.nn.utils.clip_grad_norm_([p for _, p in names if p.grad is not None], 1.0)
        # a slope that isn't finite becomes a slope of zero, without asking the GPU; how many in a row is read below
        bad = (bad + 1) * ~torch.isfinite(gnorm)
        for _, p in names:
            if p.grad is not None:
                p.grad.nan_to_num_(0.0, 0.0, 0.0)
        clock.append(("optimizer", time.perf_counter()))
        opt.step()
        clock.append(("waiting_for_gpu", time.perf_counter()))
        if cuda:  # at most 3 steps lined up
            torch.cuda.set_sync_debug_mode("default")
            ended = torch.cuda.Event(enable_timing=True); ended.record()
            ahead.append((began, ended))
            if len(ahead) > 3:
                marks.append(ahead.popleft())
                marks[-1][1].synchronize()
        clock.append(("rest", time.perf_counter()))
        state["step"] += 1; state["questions"] += b["questions"]; state["pieces"] += b["n_pieces"]
        state["pool_questions"] += b["from_pools"]; state["data"] = b["state"]
        by_kind += b["kinds"]
        answer, at = on["answer"].view(-1), on["kind"].view(-1)
        sums[0].index_add_(0, at, l.detach() * answer); sums[1].index_add_(0, at, answer.float())
        dog.step(200)
        clock.append(("", time.perf_counter()))
        for (name, x), (_, y) in zip(clock, clock[1:]):
            parts[name] += y - x
        if state["step"] % 100 == 0:
            if float(bad) >= 10:
                raise RuntimeError("ten steps or more in a row without a finite slope; the last checkpoint is untouched")
            tot, n = sums.tolist()
            sums.zero_()
            losses = {k: round(x / m, 4) for k, x, m in zip(mx.kinds, tot, n) if m}
            rec = dict(**where(), loss=loss.item(), a_loss=sum(tot) / max(sum(n), 1), lr=lr, gnorm=float(gnorm), pool_questions=state["pool_questions"],
                       pieces_per_s=round((state["pieces"] - p0) / (time.time() - t0)), minutes=round((time.time() - T0) / 60, 2),
                       ms_a_step={k: round(v * 10, 2) for k, v in parts.items()})  # of the training thread
            if len(marks) > 1:  # on the GPU itself: inside a step, and idle between one step's end and the next one's start
                inside = sum(p.elapsed_time(q) for p, q in marks) / len(marks)
                between = sum(p[1].elapsed_time(q[0]) for p, q in zip(marks, marks[1:])) / (len(marks) - 1)
                rec["gpu_ms_a_step"] = dict(inside=round(inside, 2), between=round(between, 2))
            parts.clear(); marks.clear()
            t0, p0 = time.time(), state["pieces"]
            append(run / "train_log.jsonl", dict(**rec, a_loss_by_kind=losses))
            tmp = run / "status.tmp"
            tmp.write_text(json.dumps(dict(**rec, told=keep)))
            tmp.replace(run / "status.json")
            if state["step"] % 1000 == 0:
                print(json.dumps(rec), flush=True)
        if time.time() - last_ck > a.ckpt_minutes * 60:
            checkpoint(); last_ck = time.time()
        if (time.time() - T0) / 60 > a.minutes:
            break
    done = state["pieces"] >= a.pieces
    dog.step(600)
    if not (run / "snaps" / f"{state['step']:07d}" / "done").exists():
        a.rule = ""  # nothing left to steer
        snapshot()
    checkpoint()
    if done:
        torch.save({"model": T.on_cpu(net.state_dict()), "config": c.__dict__, "state": where()}, run / "final.pt")
    saver.wait()
    for w in writers: w.join()
    if a.bench:  # is an idle GPU down to feeding it, or to the step itself? The weights are saved; these steps are thrown away
        b = feeder.next()
        on = {k: torch.from_numpy(b[k].copy()).to(dev) for k in feed.TENSORS}

        def one():
            opt.zero_grad(set_to_none=True)
            loss_of(on)[1].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        try:
            for part, n in (("alone", a.bench), ("profile", 5)):
                if cuda: torch.cuda.synchronize()
                t = time.time()
                if part == "alone":
                    for _ in range(n):
                        one(); dog.step(200)
                    launched = time.time() - t
                    if cuda: torch.cuda.synchronize()
                    print(f"BENCH alone from {time.strftime('%Y/%m/%d %H:%M:%S', time.localtime(t))} to {time.strftime('%H:%M:%S')}: {n} steps on one batch, "
                          f"{(time.time() - t) / n * 1000:.1f} ms a step, launched in {launched / n * 1000:.1f}", flush=True)
                else:
                    from torch.profiler import ProfilerActivity, profile
                    with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])) as prof:
                        for _ in range(n):
                            one()
                    (run / "bench-profile.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40) + "\n"
                                                           + (prof.key_averages().table(sort_by="self_device_time_total", row_limit=25) if cuda else ""))
        except Exception as e:  # the run itself is already saved
            print(f"BENCH failed: {type(e).__name__}: {e}", flush=True)
    feeder.close()
    dog.on = False
    (run / "state.json").write_text(json.dumps(dict(**where(), questions=state["questions"], pool_questions=state["pool_questions"], done=done,
                                                    questions_by_kind=state["questions_by_kind"], seconds=dict(before_first_step=round(t_start - T0, 1),
                                                    whole=round(time.time() - T0, 1), snapshots=round(snap_s, 1))), indent=1))
    print("stopped", json.dumps(where()), "done" if done else "to resume", flush=True)


if __name__ == "__main__":
    main()
