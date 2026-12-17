"""Write a run's next instruction (learn-ai experiment 8). live.py says what it may hold.

  python tend/tell.py RUN note.json                        or, from Python:
  from tell import tell;  tell(RUN, by="tender", saw="...", concluded="...", why="...", mix={"numbers__is_prime": 2})
"""
import json, pathlib, sys


def tell(run, **fields):
    d = pathlib.Path(run) / "instructions"
    d.mkdir(parents=True, exist_ok=True)
    n = max([int(f.stem) for f in d.glob("[0-9]*.json")], default=0) + 1
    (d / "next.tmp").write_text(json.dumps(fields, indent=1))
    (d / "next.tmp").replace(d / f"{n:03d}.json")  # whole or not there
    return n


if __name__ == "__main__":
    print(tell(sys.argv[1], **json.loads(pathlib.Path(sys.argv[2]).read_text())))
