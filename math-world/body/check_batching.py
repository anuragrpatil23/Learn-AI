"""Does asking in batches, with the shots' cache shared, give the replies of asking one at a time? (learn-ai experiment 6)
40 questions from 8 kinds and 16 sums, each also asked alone through the model's own generate()."""
import json, pathlib, sys
import torch
from ask import Qwen
H = pathlib.Path(__file__).resolve().parent
d = json.loads((H / "questions.json").read_text()); Q = d["questions"]
m = Qwen(sys.argv[1], "mps")
groups = {}
for q in Q: groups.setdefault((q["set"], q["shots"], q["kind"]), []).append(q)
ks = [k for k in groups if k[0] == "interpolate"][::7] + [k for k in groups if k[0] == "spacing" and k[1].startswith("words")]
same = n = 0
for k in ks:
    g = groups[k][::max(1, len(groups[k]) // 5)][:5]
    r = m.replies(d["shots"][k[1]], [q["q"] for q in g], k[2])
    for q, (x, e) in zip(g, r):
        ids = m.tok(d["shots"][k[1]] + q["q"] + "\n", return_tensors="pt").to("mps")
        o = m.net.generate(**ids, max_new_tokens=100, do_sample=False, stop_strings=["\n"], tokenizer=m.tok)
        y = m.tok.decode(o[0, ids.input_ids.shape[1]:]).split("\n")[0].replace("<|endoftext|>", "")
        n += 1; same += x == y
        if x != y: print("differs", k, repr(q["q"]), repr(x), repr(y))
print(f"{same} of {n} replies the same")
