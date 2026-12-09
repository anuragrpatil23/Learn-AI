"""Build the prepared Mathematics Dataset on Minerva (python -m data_job, run by labbook).

The tarball is downloaded beforehand into the dataset folder (dat-ba8885 on scratch). This job,
which needs many cores and so runs through the queue:
  1. checks the tarball's and menu.json's sha256 against experiments/experiment_03/data-sha256.txt
     (and menu.json against MENU_SHA256 below);
  2. unpacks it into <dataset>/unpacked/ (skipped when already unpacked);
  3. runs prepare.prepare(<unpacked>/mathematics_dataset-v1.0, menu.json, <dataset>/prepared);
  4. checks every prepared file's sha256 against data-sha256.txt.
It exits 1 at the first mismatch, so nothing trains on data that differs from the laptop's copy.

Settings (environment): DATASET_DIR, default /sc/arion/scratch/$USER/datasets/dat-ba8885.
"""
import hashlib
import multiprocessing
import os
import pathlib
import subprocess
import sys
import time

from labbook import Run

import prepare

HERE = pathlib.Path(__file__).resolve().parent
SHA_FILE = HERE / "experiments" / "experiment_03" / "data-sha256.txt"
TARBALL = "mathematics_dataset-v1.0.tar.gz"
MENU_SHA256 = "7ed6f2d8e6795fc85e0be0ec5468b977bd1b856f6758ba01af4cfd354dabc4c3"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def expected():
    out = {}
    for line in SHA_FILE.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def main():
    dest = pathlib.Path(os.environ.get("DATASET_DIR")
                        or f"/sc/arion/scratch/{os.environ.get('USER', 'patila06')}/datasets/dat-ba8885")
    run = Run("exp-936cac", settings={"DATASET_DIR": str(dest)})
    want = expected()
    results = {"dataset_dir": str(dest), "checked": {}, "mismatches": []}

    def check(name, path):
        got = sha256(path)
        ok = got == want.get(name)
        results["checked"][name] = got
        if not ok:
            results["mismatches"].append({"file": name, "want": want.get(name), "got": got})
        print(f"{'OK  ' if ok else 'DIFF'} {name} {got}", flush=True)
        return ok

    def stop():
        run.finish(results)
        sys.exit(1)

    menu = HERE / "menu.json"
    want["menu.json"] = MENU_SHA256
    if not check("menu.json", menu):
        stop()
    if not check(TARBALL, dest / TARBALL):
        stop()

    unpacked = dest / "unpacked"
    root = unpacked / "mathematics_dataset-v1.0"
    if not root.is_dir():
        t = time.time()
        unpacked.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xzf", str(dest / TARBALL), "-C", str(unpacked)], check=True)
        results["unpack_minutes"] = round((time.time() - t) / 60, 2)

    # prepare.py's Pool() takes os.cpu_count(), the whole node; use only the cores LSF gave us
    cores = len(os.sched_getaffinity(0))
    real_pool = multiprocessing.Pool
    prepare.mp.Pool = lambda *a, **k: real_pool(cores)
    t = time.time()
    prepare.prepare(str(root), str(menu), str(dest / "prepared"))
    results["prepare_minutes"] = round((time.time() - t) / 60, 2)
    results["cores"] = cores

    for name in want:
        if name.startswith("prepared/"):
            check(name, dest / name)
    run.finish(results)
    sys.exit(1 if results["mismatches"] else 0)


if __name__ == "__main__":
    main()
