"""Cut the dataset into piece ids once, so training only reads arrays.

For each split (train = train-easy + train-medium + train-hard; interpolate; extrapolate)
writes into <out>/<split>/:
  tokens.bin   uint16, every question as: question pieces, <sep>, answer pieces, <end>
  offsets.npy  int64 (n+1), where each question starts in tokens.bin
  sep.npy      int16 (n), position of <sep> inside its question (answer starts after it)
  kind.npy     uint8 (n), index into kinds.json
  diff.npy     uint8 (n), 0 easy, 1 medium, 2 hard (train only; 0 elsewhere)
  kinds.json   the kind names, in index order
Usage: python prepare.py <dataset dir> <menu.json> <out dir>
"""
import json, multiprocessing as mp, pathlib, sys

import numpy as np

import menu as M

DIFF = {"train-easy": 0, "train-medium": 1, "train-hard": 2}


def _cut_file(args):
    path, menu_path = args
    pieces, index, words = M.load(menu_path)
    kind = M.kind_of(path)
    sep, end = index["<sep>"], index["<end>"]
    lines = pathlib.Path(path).read_text().splitlines()
    toks, lens, seps = [], [], []
    for i in range(0, len(lines) - 1, 2):
        q = [index[p] for p in M.cut(lines[i], kind, words)]
        a = [index[p] for p in M.cut(lines[i + 1], kind, words)]
        ids = q + [sep] + a + [end]
        toks.extend(ids)
        lens.append(len(ids))
        seps.append(len(q))
    return path, np.array(toks, np.uint16), np.array(lens, np.int64), np.array(seps, np.int16)


def prepare(root, menu_path, out):
    root, out = pathlib.Path(root), pathlib.Path(out)
    splits = {"train": sorted(root.glob("train-*/*.txt")),
              "interpolate": sorted(root.glob("interpolate/*.txt")),
              "extrapolate": sorted(root.glob("extrapolate/*.txt"))}
    with mp.Pool() as pool:
        for split, files in splits.items():
            d = out / split
            d.mkdir(parents=True, exist_ok=True)
            kinds = sorted({M.kind_of(f) for f in files})
            kidx = {k: i for i, k in enumerate(kinds)}
            offsets, seps, kind_ids, diffs = [np.zeros(1, np.int64)], [], [], []
            pos = 0
            with open(d / "tokens.bin", "wb") as fh:
                for path, toks, lens, sp in pool.imap(_cut_file, [(str(f), menu_path) for f in files]):
                    toks.tofile(fh)
                    offsets.append(pos + np.cumsum(lens))
                    pos += int(lens.sum())
                    seps.append(sp)
                    p = pathlib.Path(path)
                    kind_ids.append(np.full(len(lens), kidx[M.kind_of(p)], np.uint8))
                    diffs.append(np.full(len(lens), DIFF.get(p.parent.name, 0), np.uint8))
            np.save(d / "offsets.npy", np.concatenate(offsets))
            np.save(d / "sep.npy", np.concatenate(seps))
            np.save(d / "kind.npy", np.concatenate(kind_ids))
            np.save(d / "diff.npy", np.concatenate(diffs))
            (d / "kinds.json").write_text(json.dumps(kinds, indent=0))
            n = sum(len(s) for s in seps)
            lens = np.diff(np.concatenate(offsets))
            print(split, n, "questions", pos, "pieces", "longest", int(lens.max()))


if __name__ == "__main__":
    prepare(*sys.argv[1:4])
