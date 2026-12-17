"""One generator process: reads a JSON request a line, answers with a JSON line. Started by zone.py."""
import json, pathlib, sys

out, sys.stdout = sys.stdout, sys.stderr  # nothing but answers may reach the pipe

import gen_problems as P  # noqa: E402

raw = (pathlib.Path(__file__).resolve().parent / "blocked.bin").read_bytes()
BLOCKED = {raw[i:i + 8] for i in range(0, len(raw), 8)}

for line in sys.stdin:
    r = json.loads(line)
    try:
        P.seed_all("zone", r["kind"], r["level"], r["seed"], r["chunk"])
        made, dropped = [], 0
        while len(made) < r["n"]:
            q, a = P.zone_problem(r["kind"], r["level"])
            if r["block"] and P.key(q) in BLOCKED:
                dropped += 1
                continue
            made.append([q, a])
        reply = dict(made=made, dropped=dropped)
    except Exception as e:
        reply = dict(error="{}: {}".format(type(e).__name__, e))
    out.write(json.dumps(reply) + "\n")
    out.flush()
