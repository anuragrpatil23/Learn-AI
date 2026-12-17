"""Plain facts about each position (which piece, what kind of place, what kind of question), for naming regions."""
import numpy as np


def facts(Q, at):
    from mapdata import structure
    cols, names, where = {}, [], {}
    for i, (q, p) in enumerate(at):
        where.setdefault(int(q), []).append((int(p), i))
    def put(name, i):
        cols.setdefault(name, []).append(i)
    for q, ps in where.items():
        pc = Q[q]["pieces"]
        f = structure(pc)[0]
        sep = pc.index("<sep>")
        for p, i in ps:
            put("piece " + ("space" if pc[p] == " " else pc[p]), i)
            if p: put("just after " + ("space" if pc[p - 1] == " " else pc[p - 1]), i)
            if p + 1 < len(pc): put("just before " + ("space" if pc[p + 1] == " " else pc[p + 1]), i)
            for n, v in f.items():
                if v[p]: put(n, i)
            put("kind " + Q[q]["kind"], i)
            put("topic " + Q[q]["kind"].split("__")[0], i)
            if p >= sep: put("from <sep> on", i)
            if p > 30 and p < sep: put("far into a long question", i)
            if p < 8: put("the first eight pieces", i)
    names = list(cols)
    F = np.zeros((len(at), len(names)), bool)
    for k, n in enumerate(names):
        F[cols[n], k] = True
    return names, F


OPN = {"+": "plus", "-": "minus", "*": "times", "/": "divide", "=": "equals"}
PLAIN = {"a digit": "digits", "the first digit of a number": "first digits", "the second digit of a number": "second digits",
         "the third digit of a number": "third digits", "the fourth or later digit of a number": "long numbers",
         "the last digit of a number": "last digits", "a one-digit number": "one-digit numbers", "an operator": "operators",
         "an operator touching the number before it": "operators touching a number", "the space before a number": "space before a number",
         "the space after a number": "space after a number", "the space before an operator": "space before an operator",
         "the space after an operator": "space after an operator", "a word": "words", "a single letter": "letters",
         "the answer": "the answer", "the first answer piece": "start of the answer", "the first three pieces": "start of the question",
         "from <sep> on": "the answer", "far into a long question": "late in long questions", "the first eight pieces": "start of the question"}


def say(n):
    """A fact in a few plain words, or None if it should not name a region."""
    if n in PLAIN:
        return PLAIN[n]
    sort, _, v = n.partition(" ")
    if sort == "piece":
        if v == "<sep>": return "end of the question"
        return {"space": "spaces"}.get(v) or (f"the {OPN[v]} sign" if v in OPN else f"the digit {v}" if v.isdigit() else f"'{v}'")
    if n.startswith("just after "):
        v = n[11:]
        if v == "<sep>": return "start of the answer"
        return "after " + ("a space" if v == "space" else f"{'an' if v == '=' else 'a'} {OPN[v]} sign" if v in OPN else f"'{v}'")
    if n.startswith("just before "):
        v = n[12:]
        if v == "<sep>": return "end of the question"
        if v == "<end>": return "end of the answer"
        if not (v.isdigit() or v in OPN): return None      # inside a question these only restate the text
        return "before " + ("a space" if v == "space" else f"{'an' if v == '=' else 'a'} {OPN[v]} sign" if v in OPN else f"'{v}'")
    if sort in ("kind", "topic"):
        k = v.split("__")[-1].replace("_", " ")
        return ("number sequence" if k.startswith("sequence") else k) + " questions"
    return None


def family(w):
    """The broad sort a plain name belongs to; used when a region has no one fact in common."""
    if w.startswith("before '") and w[8:-1].isdigit(): return "the next digit"
    if "answer" in w or w == "end of the question": return "the answer"
    if w.endswith(" questions") and not w.startswith("late"): return "type of question"
    if "digit" in w or w == "long numbers" or (w.startswith("after '") and w[7:-1].isdigit()): return "digits and numbers"
    if "space" in w: return "spaces"
    if "operator" in w or "sign" in w: return "operators"
    if w.startswith(("late in", "start of")): return "place in the question"
    return "words, letters and marks"
