"""Put every body's replies side by side (learn-ai experiment 6). Reads questions.json and out/<body>/, writes out/table.json and prints."""
import collections, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
QS = json.loads((HERE / "questions.json").read_text())["questions"]
ORDER = ["maths-1m-rerun", "maths-10m", "maths-30m", "maths-300m", "maths-3b", "qwen-0.6b", "qwen-1.7b", "qwen-4b", "qwen-8b"]


def drops_first(q, reply):
    """A wrong reply that is what the sum gives with the first number gone: b, or -b for a minus."""
    return reply in {str(q["second"]), "-" + str(q["second"])} if q["kind"] == "-" else reply == str(q["second"])


def main():
    T = {}
    for body in ORDER:
        rows = [r for f in (HERE / "out" / body).glob("*.json") for r in json.loads(f.read_text())]
        if not rows:
            continue
        cells = collections.defaultdict(list)
        for r in rows:
            q, ok = QS[r["id"]], r["right"]
            s = q["set"]
            if s in ("interpolate", "extrapolate"):
                cells[s, q["kind"]].append(ok)
            elif s == "spacing":
                key = (s, q["style"], q["kind"], q["digits"], q["spell"])
                cells[key].append(ok)
                cells[("drops first",) + key[1:]].append(not ok and drops_first(q, r["reply"]))
            elif s == "digits":
                cells[s, "first", q["first"]].append(ok)
                cells[s, "second", q["second"]].append(ok)
            elif s == "length":
                cells[s, q["kind"], q["size"]].append(ok)
            else:
                cells[s, q["family"], q["q"]].append(ok)
            if not r["ended"]:
                cells["stopped", s].append(True)
        m = {" | ".join(map(str, k)): (len(v) if k[0] == "stopped" else round(sum(v) / len(v), 4)) for k, v in cells.items()}
        for s in ("interpolate", "extrapolate"):  # mean over kinds, as the paper
            v = [x for k, x in m.items() if k.startswith(s)]
            if v:
                m[f"{s} (mean of {len(v)} kinds)"] = round(sum(v) / len(v), 4)
        T[body] = m
    (HERE / "out/table.json").write_text(json.dumps(T, indent=1))
    keys = sorted({k for m in T.values() for k in m}, key=lambda k: (k.split(" ")[0], k))
    print("| |" + "|".join(T) + "|")
    for k in keys:
        print(f"|{k}|" + "|".join(f"{m.get(k, '')}" for m in T.values()) + "|")


main()
