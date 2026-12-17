"""Are the kinds that fell at snapshot 10 really getting worse? Training answer loss per kind, averaged over 2,500 steps, and what the model wrote."""
import json, os, pathlib
R = pathlib.Path(os.environ["RUN"]); L = [json.loads(l) for l in open(R / "train_log.jsonl")]
K = ["probability__swr_p_level_set", "probability__swr_p_sequence", "numbers__list_prime_factors", "numbers__gcd", "arithmetic__mul_div_multiple", "polynomials__evaluate", "comparison__pair"]
for k in K:
    print(k, [round(sum(x["a_loss_by_kind"].get(k, 0) for x in L if at < x["step"] <= at + 2500) / 25, 4) for at in range(240000, 300001, 5000) if L[-1]["step"] >= at + 2500])
r = {s: json.loads((R / "snaps" / s / "replies.json").read_text()) for s in ("0270000", "0300000")}
m = [json.loads((R / "snaps" / f"{s:07d}" / "measure.json").read_text()) for s in range(180000, 300001, 30000)]
for k in K[:2]:
    print(k, "by difficulty over snapshots", {d: [x["by_cell"][f"{k}|{d}"]["accuracy"] for x in m] for d in ("easy", "medium", "hard")}, "answer loss", [x["by_kind"][k]["answer_loss"] for x in m])
    for a, b in zip(r["0270000"][k], r["0300000"][k]):
        if not b["right"]: print("  ", b["q"][:110], "| right", b["answer"], "| was", a["model"], "| now", b["model"])
