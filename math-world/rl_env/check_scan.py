"""Does the overlap scan find a question that is there? Plants two known questions from every DeepMind file and scans all files."""
import collections, itertools, multiprocessing as mp
import build_tests as B

if __name__ == "__main__":
    files, planted = sorted(B.DATA.glob("*/*.txt"), key=lambda f: -f.stat().st_size), {}
    for f in files:
        with open(f) as h:
            qs = [l.rstrip("\n") for l in itertools.islice(h, 0, 20001, 2)]
        planted[f.parent.name, f.stem] = {qs[0], qs[-1]}
    wanted = set().union(*planted.values())
    with mp.Pool(8, B._start, (wanted,)) as pool:
        found = {(s, k): got for s, k, got in pool.imap_unordered(B.scan, files)}
    print("files", len(files), "planted", len(wanted), "files whose own planted questions were not found:",
          [k for k in planted if not planted[k] <= found[k]])
