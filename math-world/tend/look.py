"""Look inside a snapshot (learn-ai experiment 8). Runs on a CPU; nothing here touches the training job.

  python tend/look.py RUN                             the snapshots so far, with accuracy and loss
  python tend/look.py RUN STEP "What is 4 + 3?" ...   what the model at STEP answers
  python tend/look.py RUN STEP STEP2                  the kinds that moved most between two snapshots

  from look import at;  L = at(RUN, STEP)             interp/hooks.py's Lens: L.run(question, edit=...) gives every head,
                                                      neuron and stream, and takes changes; L.generate(question)
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "interp"))


def snaps(run):
    return sorted(d.parent for d in pathlib.Path(run).glob("snaps/*/done"))


def at(run, step, dev=None):
    from hooks import Lens
    return Lens(dev=dev, path=pathlib.Path(run) / "snaps" / f"{int(step):07d}" / "weights.pt")


def measured(run, step):
    return json.loads((pathlib.Path(run) / "snaps" / f"{int(step):07d}" / "measure.json").read_text())


if __name__ == "__main__":
    run, rest = sys.argv[1], sys.argv[2:]
    if not rest:
        for d in snaps(run):
            m = json.loads((d / "measure.json").read_text())
            print(d.name, f"{m['share']:.1%}", m["all_kinds"], m["spacing"], {k: v["accuracy"] for k, v in m["pools"].items()})
    elif len(rest) == 2 and rest[1].isdigit():
        a, b = (measured(run, s)["by_kind"] for s in rest)
        for k in sorted(a, key=lambda k: b[k]["accuracy"] - a[k]["accuracy"]):
            print(f"{b[k]['accuracy'] - a[k]['accuracy']:+.3f}  {a[k]['accuracy']:.3f} to {b[k]['accuracy']:.3f}  {k}")
    else:
        L = at(run, rest[0])
        for q in rest[1:]:
            print(q, "->", L.generate(q))
