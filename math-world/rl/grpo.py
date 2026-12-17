"""Train a maths model against the rule itself, answers only (GRPO; learn-ai experiment 4).

Each step: draw --k attempts at each of --problems problems, reward 1 for an exact match and 0 otherwise. An attempt's
advantage is its reward minus its group's mean, divided by the group's spread. A group whose attempts are all right or
all wrong has no spread and is skipped (and counted). The loss is on the answer pieces (and <end>) only: the clipped
policy gradient of PPO, plus --kl times the KL from the model to the starting model, worked out over the whole menu at
each answer place. Both are averaged over an attempt's pieces, then over attempts, as in the GRPO paper. Each kind's
level moves to keep the model right about 30 to 70% of the time (problems.Levels).

Checkpoints load in evaluate.py and score.py like any final.pt. A stopped run resumes from <out>/ckpt.pt.

  python rl/grpo.py --ckpt data/runs/maths-30m/final.pt --out <dir> --kinds arithmetic__add_sub_multiple --steps 300
"""
import argparse, collections, functools, json, math, os, pathlib, sys, time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import problems as Pr  # noqa: E402  (also puts math-world on the path)
import sample as Sa  # noqa: E402
import model as Mo  # noqa: E402
from evaluate import load  # noqa: E402


def cores():
    """The cores this job may use. os.cpu_count() gives the whole node's (96 on Minerva, where a job is bound to its own 8)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def advantages(right):
    """right: (n, k) bool. Returns advantages (n, k) and which groups have both right and wrong attempts."""
    r = right.astype(np.float64)
    spread = r.std(1, keepdims=True)
    use = spread[:, 0] > 0
    return np.where(use[:, None], (r - r.mean(1, keepdims=True)) / np.where(spread > 0, spread, 1), 0.0), use


def rows_of(probs, s, use):
    """The kept groups' attempts as one list: (prompt ids, answer ids with <end>), and their place (group, attempt)."""
    out, where = [], []
    for i in np.where(use)[0]:
        for j in range(s["tokens"].shape[1]):
            out.append((probs[i]["prompt"], s["tokens"][i, j, :s["length"][i, j]].tolist()))
            where.append((i, j))
    return out, np.array(where).reshape(-1, 2)


def stack(rows, dev):
    """Padded on the right, where a left-to-right model cannot see it. Returns input, target, and answer places."""
    T = max(len(p) + len(a) - 1 for p, a in rows)
    whole = np.zeros((len(rows), T + 1), np.int64)
    for r, (p, a) in enumerate(rows):
        whole[r, :len(p) + len(a)] = p + a
    P, L = np.array([len(p) for p, _ in rows])[:, None], np.array([len(p) + len(a) for p, a in rows])[:, None]
    at = np.arange(T)[None]
    on = ((at >= P - 1) & (at < L - 1)).astype(np.float32)
    return tuple(torch.from_numpy(t).to(dev) for t in (whole[:, :-1], whole[:, 1:], on))


def shares(net, x, temperature, amp):
    """Log shares over the menu at each place, at the temperature the attempts were drawn at."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        s = net(x)
    return (s.float() / temperature).log_softmax(-1)


def by_length(lens, idx, places):
    """Split idx into parts with like lengths together, so little of each part is padding, and no part holding more than
    `places` places (attempts times length), which is what sets the memory a pass needs. With each part, the length it
    needs, rounded up to 8."""
    idx = idx[np.argsort(-lens[idx], kind="stable")]
    i = 0
    while i < len(idx):
        T = -(-int(lens[idx[i]]) // 8) * 8
        n = max(1, places // T)
        yield idx[i:i + n], T
        i += n


def update(net, ref, opt, rows, adv, a, dev, amp, rng):
    """The optimiser steps on one batch of attempts. Returns the averages to log."""
    n = len(rows)
    X, Y, On = stack(rows, dev)  # put together once, then only cut up on the GPU
    Adv = torch.tensor(adv, dtype=torch.float32, device=dev)[:, None]
    lens = np.array([len(p) + len(q) - 1 for p, q in rows])
    Old = torch.zeros_like(On)
    with torch.no_grad():  # the shares before any step, worked out the same way as in training
        for part, T in by_length(lens, np.arange(n), a.micro_places):
            at = torch.from_numpy(part).to(dev)
            x, y = X[at, :T], Y[at, :T]
            Old[at, :T] = shares(net, x, a.temperature, amp).gather(-1, y[..., None])[..., 0]
    tot = collections.defaultdict(float)
    steps = 0
    for _ in range(a.epochs):
        order = rng.permutation(n)
        for part in np.array_split(order, max(1, round(n / a.minibatch))):
            opt.zero_grad(set_to_none=True)
            got = torch.zeros(5, device=dev)
            for mic, T in by_length(lens, part, a.micro_places):
                at = torch.from_numpy(mic).to(dev)
                x, y, on, A, before = X[at, :T], Y[at, :T], On[at, :T], Adv[at], Old[at, :T]
                logp = shares(net, x, a.temperature, amp)
                with torch.no_grad():
                    start = shares(ref, x, a.temperature, amp)
                lp = logp.gather(-1, y[..., None])[..., 0]
                ratio = torch.exp((lp - before) * on)
                gain = torch.minimum(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A)
                kl = (logp.exp() * (logp - start)).sum(-1)
                each = on / on.sum(1, keepdim=True) / len(part)  # mean over an attempt's pieces, then over attempts
                pg, klm = -(gain * each).sum(), (kl * each).sum()
                (pg + a.kl * klm).backward()
                with torch.no_grad():
                    spread = -(logp.exp() * logp).sum(-1)
                    got += torch.stack([pg.detach(), klm.detach(), (((ratio - 1).abs() > a.clip) * each).sum(),
                                        (spread * each).sum(), ((before - lp) * each).sum()])
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad)
            vals = got.tolist() + [float(norm)]
            if not all(math.isfinite(v) for v in vals):
                raise RuntimeError(f"a loss or slope is not a number: {vals}")
            opt.step()
            steps += 1
            for name, v in zip(("pg_loss", "kl_start", "clipped", "entropy", "kl_step", "grad_norm"), vals):
                tot[name] += v
    return {k: v / steps for k, v in tot.items()}, steps


def write_profile(prof, path, seconds):
    """Where one part of a step went: the 25 dearest operations by the program's own time, then by the GPU's."""
    prof.__exit__(None, None, None)
    rows = prof.key_averages()
    text = [f"{seconds:.3f} s by the clock (timing every operation slows it down)",
            rows.table(sort_by="self_cpu_time_total", row_limit=25)]
    if torch.cuda.is_available():
        text.append(rows.table(sort_by="self_cuda_time_total", row_limit=25))
    path.write_text("\n\n".join(text))


def gpu_memory():
    """The GPU memory taken at most so far, and how often memory was asked of the driver (slow) or run out of."""
    if not torch.cuda.is_available():
        return {}
    m = torch.cuda.memory_stats()
    return dict(memory=dict(peak_gb=round(m["reserved_bytes.all.peak"] / 1e9, 1), driver_calls=m["segment.all.allocated"],
                            retries=m["num_alloc_retries"]))


def examples(probs, s, kinds, pieces, each=2):
    """The first problems of each kind, with every attempt and how often it came up, to read what the model does."""
    out = []
    for k in kinds:
        for i in [i for i, p in enumerate(probs) if p["kind"] == k][:each]:
            said = collections.Counter("".join(pieces[t] for t in s["tokens"][i, j, :s["length"][i, j]]) for j in range(s["tokens"].shape[1]))
            out.append(dict(kind=k, level=probs[i]["level"], question=probs[i]["question"], answer=probs[i]["answer"],
                            right=int(s["right"][i].sum()), attempts=[dict(reply=t, times=n) for t, n in said.most_common()]))
    return out


def save(path, net, config, state, **more):
    torch.save(dict(config=config, model=net.state_dict(), state=state, **more), str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the starting model (final.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", required=True, help="comma-separated kinds to train on; 'all': every kind the generator offers for RL")
    ap.add_argument("--held-out", default="", help="comma-separated kinds that must never be trained on, beside the generator's own list")
    ap.add_argument("--source", default="standin", help="'standin' (DeepMind's training files) or the generator's module, zone (rl_env/zone.py)")
    ap.add_argument("--exclude", default="", help="comma-separated jsonl test sets whose questions are never trained on (DeepMind's two sets always are)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--problems", type=int, default=1024, help="problems per step, shared evenly between the kinds unless --shares says otherwise")
    ap.add_argument("--shares", default="", help="comma-separated kind:share, e.g. comparison__sort:0.1; kinds not named divide the rest evenly")
    ap.add_argument("--k", type=int, default=16, help="attempts per problem")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-answer", type=int, default=48, help="pieces; an attempt without <end> by then is wrong")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warm-steps", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--kl", type=float, default=0.02, help="weight of the KL to the starting model")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=1, help="passes over each step's attempts")
    ap.add_argument("--minibatch", type=int, default=4096, help="attempts per optimiser step")
    ap.add_argument("--micro-places", type=int, default=65536, help="places (attempts times length) per forward pass; "
                    "training holds about 0.25 MB a place for the 30M model, so 17 GB")
    ap.add_argument("--profile-step", type=int, default=0, help="time every operation of this step and write profile.txt")
    ap.add_argument("--max-grad", type=float, default=1.0)
    ap.add_argument("--start-level", type=int, default=1)
    ap.add_argument("--low", type=float, default=0.3)
    ap.add_argument("--high", type=float, default=0.7)
    ap.add_argument("--need", type=int, default=256, help="problems at a level before it may move")
    ap.add_argument("--hold-levels", type=int, default=0, help="1: keep every kind at --start-level")
    ap.add_argument("--sample-batch", type=int, default=20480, help="attempts decoded at once, if --cache-gb allows")
    ap.add_argument("--cache-gb", type=float, default=24)
    ap.add_argument("--ckpt-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    return ap


def make_feed(a, kinds):
    """The problems' source, put together in the process that makes them."""
    source = Pr.StandIn() if a.source == "standin" else Pr.Generator(a.source)
    exclude = {d["question"] for name in ["interpolate", "extrapolate"] + [x for x in a.exclude.split(",") if x]
               for d in Pr.read_set(name)}
    return Pr.Feed(source, Pr.Levels(kinds, source.top, a.start_level), kinds, a.problems, a.seed, exclude,
                   [x for x in a.held_out.split(",") if x], {x.split(":")[0]: float(x.split(":")[1]) for x in a.shares.split(",") if x})


def main():
    a = parser().parse_args()
    dev = device()
    amp = dev == "cuda"
    torch.set_float32_matmul_precision("high")
    threads_before = torch.get_num_threads()
    torch.set_num_threads(min(2, cores()))  # the arithmetic is on the GPU; the generator's processes need the cores
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    source = Pr.StandIn() if a.source == "standin" else Pr.Generator(a.source)
    kinds = list(source.m.TRAIN_KINDS) if a.kinds == "all" else [k for k in a.kinds.split(",") if k]
    levels = Pr.Levels(kinds, source.top, a.start_level, a.low, a.high, a.need, bool(a.hold_levels))
    feed = Pr.Apart(functools.partial(make_feed, a, kinds), levels)
    pieces = Pr.Cutter().pieces

    ref, _ = load(a.ckpt, dev)
    net, _ = load(a.ckpt, dev)
    config = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    step, spent = 0, 0.0
    if (out / "ckpt.pt").exists():
        s = torch.load(out / "ckpt.pt", map_location=dev, weights_only=False)
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        levels.load(s["levels"])
        step, spent = s["state"]["rl_steps"], s["state"]["seconds"]
        print(f"resumed at step {step}", flush=True)
    feed.start(step)
    (out / "config.json").write_text(json.dumps(dict(vars(a), device=dev, cores=cores(), torch_threads=torch.get_num_threads(),
                                                     torch_threads_by_default=threads_before,
                                                     params=net.params()), indent=1))
    log = open(out / "rl_log.jsonl", "a")
    gen = torch.Generator(device=dev)
    began = time.time()

    def keep(name):
        state = dict(rl_steps=step, seconds=spent + time.time() - began, start=a.ckpt, kinds=kinds)
        save(out / name, net, config, state, **(dict(opt=opt.state_dict(), levels=levels.state()) if name == "ckpt.pt" else {}))

    probs = s = prof = None
    while step < a.steps and time.time() - began < a.minutes * 60:
        t0 = time.time()
        probs = feed.get(step)
        t1 = time.time()
        if step + 1 == a.profile_step:
            acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if amp else [])
            prof = torch.profiler.profile(activities=acts)
            prof.__enter__()
        gen.manual_seed(a.seed * 1_000_003 + step)
        s = Sa.sample(net, [p["prompt"] for p in probs], [p["gold"] for p in probs], a.k, a.temperature, dev,
                      new=a.max_answer, batch=a.sample_batch, cache_gb=a.cache_gb, bf16=amp, gen=gen)
        t2 = time.time()
        if prof is not None:
            write_profile(prof, out / "profile-sampling.txt", t2 - t1)
            prof = torch.profiler.profile(activities=acts)
            prof.__enter__()
        rate = s["right"].mean(1)
        if step == 0:
            (out / "examples_first.json").write_text(json.dumps(examples(probs, s, kinds, pieces), indent=1))
        per = {}
        for k in kinds:
            sel = np.array([p["kind"] == k for p in probs])
            lv = [p["level"] for p in probs if p["kind"] == k][0]
            per[k] = dict(level=lv, right=round(float(rate[sel].mean()), 4),
                          all_right=int((rate[sel] == 1).sum()), all_wrong=int((rate[sel] == 0).sum()), problems=int(sel.sum()))
            levels.update(k, lv, rate[sel])
        adv, use = advantages(s["right"])
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warm_steps))
        stats, steps = {}, 0
        if use.any():
            rows, where = rows_of(probs, s, use)
            stats, steps = update(net, ref, opt, rows, adv[where[:, 0], where[:, 1]], a, dev, amp,
                                  np.random.default_rng([a.seed, step]))
        t3 = time.time()
        if prof is not None:
            write_profile(prof, out / "profile-update.txt", t3 - t2)
            prof = None
        step += 1
        line = dict(step=step, reward=round(float(rate.mean()), 4), skipped_all_right=int((rate == 1).sum()),
                    skipped_all_wrong=int((rate == 0).sum()), kept=int(use.sum()), never_ended=int(s["stopped"].sum()),
                    opt_steps=steps, **{k: round(v, 6) for k, v in stats.items()}, kinds=per, dropped=feed.dropped, generator_failed=feed.failed, excluded=feed.excluded, began=round(t0, 2),
                    wait_s=round(t1 - t0, 3), sample_s=round(t2 - t1, 3), update_s=round(t3 - t2, 3),
                    sampling={n: round(v, 3) for n, v in s["work"].items()}, **gpu_memory())
        log.write(json.dumps(line) + "\n")
        log.flush()
        if step % 10 == 0 or step == 1:
            print(step, f"reward {line['reward']:.3f} kept {line['kept']}/{len(probs)} "
                  f"(all right {line['skipped_all_right']}, all wrong {line['skipped_all_wrong']}) "
                  f"kl {stats.get('kl_start', 0):.4f} clipped {stats.get('clipped', 0):.3f} slope {stats.get('grad_norm', 0):.2f} "
                  f"wait {t1 - t0:.2f} sample {t2 - t1:.2f} update {t3 - t2:.2f} s",
                  {k: (v["level"], v["right"]) for k, v in per.items()}, flush=True)
        if step % a.ckpt_steps == 0:
            keep("ckpt.pt")
    if probs is not None:
        (out / "examples.json").write_text(json.dumps(examples(probs, s, kinds, pieces), indent=1))
    keep("ckpt.pt")
    if step >= a.steps:
        keep("final.pt")
    print(f"done: {step} steps, {time.time() - began:.0f} s", flush=True)
    os._exit(0)  # the batch being made ahead is not needed


if __name__ == "__main__":
    main()
