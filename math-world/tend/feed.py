"""Makes the batches in a process of its own (learn-ai experiment 8), so that making them and training never take turns
for one Python. The process holds the training text. Batches come over in shared memory, 8 made ahead."""
import multiprocessing as mp, os, pathlib, sys, time
from multiprocessing import shared_memory

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tend"))
import mix as Mx   # noqa: E402
import train as T  # noqa: E402

TENSORS = dict(x=torch.int64, y=torch.int64, doc=torch.int64, kind=torch.int64, answer=torch.bool)
AHEAD = 8


def views(memory, batch):
    """The 5 arrays of each slot, laid out in one block of shared memory."""
    out, at = [], 0
    for _ in range(AHEAD):
        slot = {}
        for k, d in TENSORS.items():
            slot[k] = np.ndarray((batch, T.WINDOW), np.bool_ if d == torch.bool else np.int64, memory.buf, at)
            at += slot[k].nbytes
        out.append(slot)
    return out


def size(batch):
    return AHEAD * batch * T.WINDOW * (4 * 8 + 1)


def work(pipe, name, data, batch, seed, ram, per_kind):
    torch.set_num_threads(1)
    Mx.PER_KIND = per_kind
    memory = shared_memory.SharedMemory(name=name)
    slots, free, gen = views(memory, batch), [], None
    try:
        m = Mx.Mix(data, ram=ram)
        pipe.send(("ready", (m.kinds, m.area_of_kind, m.cells, m.sizes, m.n_base), Mx.Row(m, m.probes)))
        while True:
            while pipe.poll(0 if free and gen else None):  # with nothing to fill, wait for word
                what, value = pipe.recv()
                if what == "free": free.append(value)
                elif what == "pool": m.add_pool(value)
                elif what == "shares": m.now = value
                elif what == "start": gen = m.batches(value, batch, seed); free = list(range(AHEAD))
                if free and gen and not pipe.poll(0):
                    break
            b, state = next(gen)
            s = free.pop(0)
            slots[s]["x"][:], slots[s]["y"][:], slots[s]["doc"][:] = b["x"], b["y"], b["doc"]
            slots[s]["kind"][:] = np.maximum(b["kind_at"], 0)
            slots[s]["answer"][:] = (b["part"] == 2) & (b["y"] >= 0)
            pipe.send(("batch", s, dict(questions=b["questions"], kinds=b["kinds"], from_pools=b["from_pools"],
                                        n_pieces=int((b["doc"] < 1000).sum()), state=state)))
    except (EOFError, ConnectionError, KeyboardInterrupt):
        pass  # training has ended
    except BaseException as e:
        pipe.send(("error", f"{type(e).__name__}: {e}"))
        raise


class Feeder:
    """Training's side of it."""
    def __init__(self, data, batch, seed, ram):
        self.memory = shared_memory.SharedMemory(create=True, size=size(batch))
        self.slots = views(self.memory, batch)
        self.pipe, theirs = mp.get_context("spawn").Pipe()
        self.process = mp.get_context("spawn").Process(target=work, args=(theirs, self.memory.name, str(data), batch, seed, ram, Mx.PER_KIND), daemon=True)
        self.process.start()
        theirs.close()  # so that its death is heard here
        self.cells = None

    def _hear(self):
        try:
            got = self.pipe.recv()
        except EOFError:
            raise RuntimeError("the process that makes the batches died") from None
        if got[0] == "error":
            raise RuntimeError("making batches: " + got[1])
        return got

    def ready(self, state):
        """Waits until the text is read. Returns the probes. Pools and shares can be set from here on."""
        _, about, probes = self._hear()
        self.cells, self.state = Mx.Cells(*about), state
        return probes

    def add_pool(self, path):
        self.cells.add_pool(path)
        self.pipe.send(("pool", str(path)))

    def set_shares(self, shares):
        self.pipe.send(("shares", shares))
        if self.state is not None:
            self.pipe.send(("start", self.state))
            self.state = None

    def next(self):
        _, slot, about = self._hear()
        return dict(self.slots[slot], slot=slot, **about)

    def done_with(self, b):
        self.pipe.send(("free", b["slot"]))

    def close(self):
        self.pipe.close()
        self.process.join(10)
        self.slots = None
        try:
            self.memory.close()
        except BufferError:  # a batch is still in someone's hands; the memory goes with this process
            pass
        self.memory.unlink()
