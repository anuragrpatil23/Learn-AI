"""Outside test sets for the maths models (learn-ai experiment 4): other people's questions in DeepMind's notation.

Three files in data/new_tests/outside/, fields question, answer, kind, area, source:
  math_easy.jsonl    MATH (Hendrycks 2021), levels 1 and 2 of algebra, prealgebra, number theory, and counting
                     and probability; LaTeX rewritten as DeepMind writes maths
  svamp.jsonl        SVAMP (Patel 2021), one- and two-step sums told as short stories
  svamp_bare.jsonl   the same SVAMP sums, line for line, as bare DeepMind-style questions: the control that
                     separates "can't read it" from "can't do the maths"
Beside each, <name>.sidecar.jsonl holds, line for line, the original question and answer, the number of pieces,
the share of words outside the menu and flags; report.json holds the counts, the drop reasons and the sha256s.

A question is dropped, never patched by hand, when its notation or answer has no DeepMind form.

  python outside_test.py <download dir> data/new_tests/outside [--fetch]     (needs pyarrow, sympy)
"""
import argparse, collections, hashlib, json, pathlib, re, statistics, urllib.request
from fractions import Fraction

import pyarrow.parquet as pq
import sympy

import menu

HERE = pathlib.Path(__file__).parent
MATH = ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3")
SVAMP = ("ChilleD/SVAMP", "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef")
SUBJECTS = ("algebra", "prealgebra", "number_theory", "counting_and_probability")
FILES = {MATH: [f"{s}/{p}-00000-of-00001.parquet" for s in SUBJECTS for p in ("train", "test")],
         SVAMP: ["train.json", "test.json"]}
LONGEST_TRAINED = 187  # pieces, question and answer (experiment 3 notes)
WINDOW = 512
PIECES, INDEX, WORDS = menu.load(HERE / "menu.json")


class Drop(Exception):
    pass


# ---------------------------------------------------------------- LaTeX to DeepMind's notation
TOK = re.compile(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|\.\d+|[A-Za-z]|\s+|.", re.S)
SKIP = {"\\left", "\\right", "\\,", "\\!", "\\;", "\\:", "\\ ", "\\quad", "\\qquad", "\\displaystyle", "\\big",
        "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\allowbreak"}
RELATION = {"=": "=", "<": "<", ">": ">", "\\le": "<=", "\\leq": "<=", "\\ge": ">=", "\\geq": ">=", "\\ne": "!=",
            "\\neq": "!=", "\\lt": "<", "\\gt": ">"}
TEXT = {"\\text", "\\mbox", "\\textrm", "\\mathrm", "\\textbf", "\\textit", "\\mathbf", "\\emph"}


class Maths:
    """One formula. `functions` holds the letters that are functions in this question, so f(x) is not f*(x)."""

    def __init__(self, s, functions=frozenset()):
        s = re.sub(r"(?<=\d)(?:,\\!|\{,\}|,)(?=\d{3}(?!\d))", "", s)
        self.t = [x for x in TOK.findall(s) if not x.isspace() and x not in SKIP]
        self.i, self.functions = 0, functions

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        if self.i >= len(self.t):
            raise Drop("broken LaTeX")
        self.i += 1
        return self.t[self.i - 1]

    def group(self):
        """The raw tokens of the next {...}, or the next single token, as a Maths."""
        x = self.next()
        m = Maths("", self.functions)
        if x in ("\\frac", "\\dfrac", "\\tfrac"):  # 2^\frac{1}{2}
            a, b = self.group(), self.group()
            m.t = [x, "{", *a.t, "}", "{", *b.t, "}"]
            return m
        if x != "{":
            if re.fullmatch(r"\d\d+", x):  # \frac34 and x^10 without braces take one digit
                self.i -= 1
                self.t[self.i] = x[1:]
                x = x[0]
            m.t = [x]
            return m
        depth = 1
        while True:
            x = self.next()
            depth += (x == "{") - (x == "}")
            if not depth:
                return m
            m.t.append(x)

    def factor(self):
        """(text, level): level 3 a single thing, 2 a power, 1 a fraction, 0 words or a sign."""
        x = self.next()
        if re.fullmatch(r"\d+(\.\d+)?|\.\d+", x):
            x = "0" + x if x[0] == "." else x
            if self.peek() in ("\\frac", "\\dfrac", "\\tfrac") and "." not in x:
                at = self.i
                self.i += 1
                a, b = self.group().all(), self.group().all()
                if a.isdigit() and b.isdigit():  # a mixed number, 6 3/4
                    return f"{int(x) * int(b) + int(a)}/{b}", 1
                self.i = at
            return x, 3
        if x.isalpha() and len(x) == 1:
            rest = re.match(r"\([^()]*,[^()]*\)", "".join(self.t[self.i:]))  # a point, A(1, 2)
            if self.peek() == "(" and (x in self.functions or rest):
                self.i += 1
                return f"{x}({self.until(')')})", 3
            return x, 3
        if x in ("(", "[", "\\{"):
            close = {"(": ")", "[": "]", "\\{": "\\}"}[x]
            inside = self.until(close)
            if x == "[" and "(" not in inside:  # often a notation of its own, such as [x] for the whole part
                raise Drop("notation: [")
            return ("{%s}" if x == "\\{" else "(%s)") % inside, 3
        if x == "{":
            self.i -= 1
            inside = self.group().all()
            return (inside, 3) if re.fullmatch(r"\w+", inside) else (f"({inside})", 3)
        if x in ("\\frac", "\\dfrac", "\\tfrac", "\\cfrac"):
            a, b = self.group().all(), self.group().all()
            wrap = lambda s: s if re.fullmatch(r"\w+(\.\d+)?|sqrt\(\w+\)", s) else f"({s})"
            return f"{wrap(a)}/{wrap(b)}", 1
        if x == "\\sqrt":
            n = None
            if self.peek() == "[":
                self.i += 1
                n = self.until("]")
            inside = self.group().all()
            if n:
                return f"({inside})**(1/{n})", 2
            return f"sqrt({inside})", 3
        if x in ("\\binom", "\\dbinom", "\\tbinom"):
            return f"({self.group().all()} choose {self.group().all()})", 3
        raise Drop("notation: " + x)

    def until(self, close):
        m = Maths("", self.functions)
        depth = {"(": 0, "[": 0, "\\{": 0}
        pair = {")": "(", "]": "[", "\\}": "\\{"}
        while True:
            x = self.next()
            if x == close and not depth[pair[close]]:
                return m.all()
            if x in depth:
                depth[x] += 1
            elif x in pair:
                depth[pair[x]] -= 1
            m.t.append(x)

    def all(self):
        out, prev, power = "", None, False  # prev: None at a start, "op" after an operator, "item" after a factor
        while self.peek() is not None:
            x = self.peek()
            if x in ("+", "-"):
                self.i += 1
                out += f" {x} " if prev == "item" else x
                prev = "op"
            elif x in ("*", "\\cdot", "\\times", "/", "\\div"):
                if prev != "item":
                    raise Drop("broken LaTeX")
                self.i += 1
                out += "/" if x in ("/", "\\div") else "*"
                prev = "div" if x in ("/", "\\div") else "op"
            elif x in RELATION:
                self.i += 1
                out = out.rstrip() + f" {RELATION[x]} "
                prev = None
            elif x in (",", ":", ";"):
                self.i += 1
                out += ", " if x in ",;" else ":" if prev == "item" else ": "
                prev = None
            elif x in (".", "?"):
                self.i += 1
                out += x
            elif x in ("\\ldots", "\\dots", "\\cdots", "\\dotsb", "\\dotsc"):
                self.i += 1
                out += "..."
                prev = "item"
            elif x in TEXT:
                self.i += 1
                raw = self.group().t
                raise Drop("words inside a formula") if raw else Drop("broken LaTeX")
            elif x == "~":
                self.i += 1
            else:
                digit = x[0].isdigit() or x[0] == "."
                s, level = self.factor()
                if self.peek() == "!":
                    self.i += 1
                    s, level = s + "!", 3
                if self.peek() == "^":
                    self.i += 1
                    e = self.group().all()
                    s = (s if level == 3 else f"({s})") + "**" + (e if re.fullmatch(r"\w+", e) else f"({e})")
                    level = 2
                if self.peek() == "_":
                    raise Drop("notation: subscript")
                if prev == "item":
                    if digit and not power and out[-1] not in ")!":
                        raise Drop("broken LaTeX")
                    out += "*"
                if prev == "div" and level == 1:
                    s = f"({s})"
                out += s
                prev, power = "item", level == 2
        return out.strip()


def functions_of(text):
    """Letters used as functions: f, g, h, and any letter defined as X(letter) = ..."""
    return {"f", "g", "h"} | set(re.findall(r"(?<![A-Za-z\\])([A-Za-z])\([a-z](?:,\s*[a-z])*\)\s*=", text))


def prose(s):
    s = re.sub(r"\\text(?:bf|it|rm)?\{([^{}]*)\}|\\emph\{([^{}]*)\}", lambda m: m.group(1) or m.group(2) or "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.replace("``", "").replace("''", "").replace("~", " ").replace("\\ ", " ").replace("\\%", "%")
    if "\\" in s:
        raise Drop("notation: " + re.search(r"\\(?:[A-Za-z]+|.)", s).group())
    return s


def money(s):
    s = re.sub(r"(?<=\d)(?:,\\!|\{,\}|,)(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\\\$\s*(\d[\d,]*(?:\.\d+)?|\.\d+)", lambda m: m.group(1).replace(",", "") + "\\ dollars", s)
    if "\\$" in s:
        raise Drop("notation: money without a number")
    return s


def formula(s, functions):
    """One $...$: units in words and money are set apart from the maths."""
    s = s.strip()
    bare = re.fullmatch(r"([0-9a-z]+)_\{?(\d+)\}?([.,?]?)", s)  # a number in a base
    if bare:
        return f"{bare.group(1)} (base {bare.group(2)}){bare.group(3)}"
    s = re.sub(r"(?<![\w}])(\d+)_\{?(\d+)\}?", r"\1\\BASE{\2}", s)
    parts = re.split(r"(\\(?:text|mbox|textrm|mathrm)\{[^{}]*\}|\\ dollars|\\%|\\BASE\{\d+\})", s)
    if len(parts) == 1:
        return Maths(s, functions).all()
    if any(p.startswith("\\BASE") for p in parts):
        # sums of numbers in bases: 62 (base 7) + 34 (base 5)
        out = ""
        for p in parts:
            m = re.fullmatch(r"\\BASE\{(\d+)\}", p)
            if m:
                out += f" (base {m.group(1)})"
            elif re.fullmatch(r"\s*(?:[-+=]|\\times|\\cdot)?\s*\d*\s*[.,?]?\s*", p):
                p = re.sub(r"\\times|\\cdot", "*", p)
                out += re.sub(r"\s*([-+=*])\s*", r" \1 ", p) if out else p.strip()
            else:
                raise Drop("notation: subscript")
        return out.strip()
    out = ""
    for p in parts:
        if p == "\\ dollars":
            out = out.rstrip() + " dollars"
        elif p == "\\%":
            out = out.rstrip() + " percent"
        elif p.startswith("\\"):
            m = re.fullmatch(r"\\(?:text|mbox|textrm|mathrm)\{([^{}]*)\}", p)
            out = out.rstrip() + " " + prose(m.group(1)).strip() if m else out + Maths(p, functions).all()
        elif p.strip():
            if re.match(r"\s*[\^_]", p):
                raise Drop("notation: power of a unit")
            piece = Maths(p, functions).all()
            lead = re.match(r"\s*([-+])", p)
            if lead and out:
                piece = f"{lead.group(1)} {piece[1:].strip()}"
            elif re.match(r"\s*(\\cdot|\\times|\\div|[/*])", p):
                raise Drop("words inside a formula")
            out = out.rstrip() + (" " if out else "") + piece
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", out)).strip()


def fold(text):
    """Capitals the menu has no piece for (B, J, K, N, ...) become small letters, unless that would merge two names."""
    text = re.sub(r"\b[A-Z]{2,}\b", lambda m: m.group() if m.group() in WORDS or all(c in INDEX for c in m.group())
                  else m.group().lower(), text)
    for c in sorted(set(re.findall(r"[A-Z]", text))):
        if c in INDEX:
            continue
        if re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", text) and \
           re.search(rf"(?<![A-Za-z']){c.lower()}(?![A-Za-z])", text):
            raise Drop("two names differ only by a capital")
        text = re.sub(c, c.lower(), text)
    return text


def clean(text):
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", " - ")
    text = re.sub(r'["“”]', "", text)
    text = re.sub(r"(\d)\s*%", r"\1 percent", text).replace(";", ",")
    text = re.sub(r"(?<![\d.])\.(?=\d)", "0.", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bdollars dollars\b", "dollars", text)
    text = re.sub(r" +([,?:]|\.(?!\.))", r"\1", text)
    text = fold(text)
    for p in menu.cut(text, "", WORDS):
        if p not in INDEX:
            raise Drop("character with no piece: " + p)
    return text


def math_question(q):
    if "[asy]" in q or "includegraphics" in q:
        raise Drop("needs a picture")
    if re.search(r"\\begin|&", q):
        raise Drop("table, matrix or lined-up equations")
    if re.search(r"figure|diagram|shown|graph\b", q):
        raise Drop("needs a picture")
    if re.search(r"\bdigits?\b|numeral", q) and re.search(r"\$[^$]*(?:\d[A-Za-z]|[A-Z]{2}|[A-Z]\d)[^$]*\$", q):
        raise Drop("letters stand for digits")
    runs = [m for f in q.split("$")[1::2] for m in re.findall(r"(?<![A-Za-z\\{])([A-Z]{2,}|([a-z])\2\2)(?![a-z])", f)]
    if any(len(m[0]) > 2 for m in runs) or \
       runs and re.search(r"triangle|angle|segment|point|letter|word|line|side", q):
        raise Drop("letters name points, sides or words")
    if re.search(r"\$[^$]*(?<![A-Za-z\\{])i(?![A-Za-z])[^$]*\$", q):
        raise Drop("complex numbers")
    q = re.sub(r"\^\{?\s*\\(?:text|mathrm|textrm|mbox)\{\s*(th|st|nd|rd)\s*\}\s*\}?\$", r"$\1", q)  # $15^{\text{th}}$
    q = money(q)
    q = re.sub(r"\\\[(.*?)\\\]", r"$\1$", q, flags=re.S).replace("$$", "$")
    parts = q.split("$")
    if len(parts) % 2 == 0:
        raise Drop("broken LaTeX")
    functions = functions_of(q)
    out = ""
    for i, p in enumerate(parts):
        if i % 2:
            f = formula(p, functions)
            if out and out[-1].isalnum():
                out += " "
            out += f
        else:
            p = prose(p)
            if out and i and p[:1].isalnum():
                out += "" if re.match(r"(th|st|nd|rd|s)\b", p) else " "
            out += p
    return clean(out)


# ---------------------------------------------------------------- answers
SAFE = re.compile(r"(?:sqrt|[a-z]|\d+(?:\.\d+)?|\*\*|[-+*/() ])+")
MONTHS = "January February March April May June July August September October November December"


def boxed(s):
    i = s.rfind("\\boxed")
    j = s.find("{", i)
    if i < 0 or j < 0:
        raise Drop("answer not found")
    depth = 0
    for k in range(j, len(s)):
        depth += (s[k] == "{") - (s[k] == "}")
        if not depth:
            return s[j + 1:k]
    raise Drop("answer not found")


def number(s):
    """Plain DeepMind number: 18.90 is 18.9, 4.0 is 4, 6/8 is 3/4."""
    if "/" in s:
        return str(Fraction(s))
    neg, s = s.startswith("-"), s.lstrip("-")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    s = s.lstrip("0") or "0"
    s = "0" + s if s[0] == "." else s
    return "-" + s if neg and s != "0" else s


def one_answer(a, question):
    m = re.fullmatch(r"([0-9a-z]+)_\{?(\d+)\}?", a)
    if m:  # DeepMind gives the digits alone
        return m.group(1)
    x = Maths(a, frozenset()).all()
    if re.fullmatch(r"-?\d+(\.\d+)?(/\d+)?", x):
        return number(x)
    if not SAFE.fullmatch(x) or re.search(r"\d{7}|\*\*\(?\d{3}", x):
        raise Drop("answer: no DeepMind form")
    names = {c: sympy.Symbol(c) for c in re.findall(r"(?<![a-z])[a-z](?![a-z])", x)}
    e = sympy.parse_expr(x, local_dict={**names, "sqrt": sympy.sqrt}, evaluate=True)
    if re.search(r"[Ff]actor", question) and "(" in x:
        e = sympy.factor(e)  # sympy multiplies 15*(3*x + 2) out by itself
    return str(e)  # DeepMind's answers are printed by sympy


def math_answer(a, question):
    a = a.strip().rstrip(".")
    if re.search(r"mixed number|scientific notation", question):
        raise Drop("answer: asks for a form DeepMind never uses")
    if "\\%" in a or a.endswith("%"):
        if not re.search(r"percent|%", question):
            raise Drop("answer: a percentage the question doesn't ask for")
        a = re.sub(r"\\?%", "", a)
    a = re.sub(r"\\\$|\^\{?\\circ\}?|\\!", "", a)
    word = re.fullmatch(r"\\(?:text|mbox|textbf)\{\s*\(?([A-Za-z ]+)\)?\s*\}", a)
    if word:
        w = word.group(1).strip().lower()
        if w in ("yes", "no"):
            return {"yes": "True", "no": "False"}[w]
        raise Drop("answer: a word")
    a = re.sub(r"(?:\\[ ;,]|\s)*\\(?:text|mbox|textrm|mathrm)\{[^{}]*\}(?:\^\{?\d\}?)?$", "", a).strip()  # a unit
    if not a or "\\text" in a or "\\mbox" in a:
        raise Drop("answer: a word")
    a = re.sub(r"^[a-z]\s*=\s*", "", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", a))
    if re.match(r"(\\left)?[(\[]", a) and "," in a:
        raise Drop("answer: a point or an interval")
    if re.search(r"\\(pi|infty|cup|in\b|pm|begin|log|le|ge)|[=<>]|(?<![a-z\\])i(?![a-z])", a):
        raise Drop("answer: no DeepMind form")
    parts = [one_answer(p.strip(), question) for p in a.split(",")]
    if len(parts) > 1 and not re.search(r"\border", question):
        try:
            parts.sort(key=lambda s: Fraction(s))  # DeepMind lists answers from the smallest
        except ValueError:
            raise Drop("answer: several expressions")
    return ", ".join(parts)


# ---------------------------------------------------------------- nearest DeepMind area
def area_of(q, subject):
    l = q.lower()
    if re.search(r"probability|\bchance|at random", l):
        return "probability"
    if re.search(r"\b(prime|divisor|divisible|factors? of|multiples?|remainder|divided by \d|base \d|digits?|"
                 r"least common|greatest common|rounded|nearest|integers?)\b", l) and subject != "algebra":
        return "numbers"
    if re.search(r"how many (seconds|minutes|hours|days|weeks|inches|feet|yards|centimeters|meters|grams|ounces|pounds)"
                 r"|what time|\bconvert", l) and subject != "algebra":
        return "measurement"
    if re.search(r"\b(largest|smallest|greatest|least to|order)\b", l) and subject == "prealgebra":
        return "comparison"
    if re.search(r"\b(expand|simplify|factor)\b", l) and re.search(r"(?<![a-z])[b-z](?![a-z'])", l) \
       or re.search(r"\b[fgh]\(", l) or "polynomial" in l:
        return "polynomials"
    return {"algebra": "algebra", "prealgebra": "arithmetic", "number_theory": "numbers",
            "counting_and_probability": "probability"}[subject]


# ---------------------------------------------------------------- the files
def fetch(root):
    for (repo, sha), files in FILES.items():
        for f in files:
            out = root / repo.replace("/", "__") / f
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(
                f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{f}", timeout=60).read())


def words_of(text):
    return [p for p, word in menu.runs(text, "") if word]


def write(out, name, rows, sides, total, dropped):
    for r, s in zip(rows, sides):
        q, a = (menu.cut(r[k], r["kind"], WORDS) for k in ("question", "answer"))
        if any(p not in INDEX for p in q + a):
            raise SystemExit(f"no piece: {r}")
        w = words_of(r["question"])
        s.update(question_pieces=len(q), answer_pieces=len(a), words=len(w),
                 words_outside_menu=sum(x not in WORDS for x in w),
                 longer_than_trained=len(q) + len(a) > LONGEST_TRAINED)
    path = out / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{name}.sidecar.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sides))
    n = [s["question_pieces"] + s["answer_pieces"] for s in sides]
    outside = collections.Counter(x for r in rows for x in words_of(r["question"]) if x not in WORDS)
    qp = sum(s["question_pieces"] for s in sides)
    return dict(
        questions=len(rows), taken_from=total, dropped=total - len(rows), drop_share=round(1 - len(rows) / total, 4),
        drop_reasons=dict(collections.Counter(dropped).most_common()),
        pieces=dict(mean=round(statistics.mean(n), 1), question_mean=round(qp / len(n), 1), median=statistics.median(n),
                    p95=sorted(n)[int(.95 * len(n))], longest=max(n), over_187=sum(x > LONGEST_TRAINED for x in n),
                    over_512=sum(x > 512 for x in n)),
        words_outside_menu=round(sum(s["words_outside_menu"] for s in sides) / max(1, sum(s["words"] for s in sides)), 4),
        pieces_spelling_outside_words=round(sum(len(w) * c for w, c in outside.items()) / qp, 4),
        questions_all_words_in_menu=sum(not s["words_outside_menu"] for s in sides),
        commonest_outside=outside.most_common(25),
        areas=dict(collections.Counter(r["area"] for r in rows).most_common()),
        kinds=dict(collections.Counter(r["kind"] for r in rows).most_common()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def make_math(root):
    rows, sides, dropped, total, seen = [], [], [], 0, set()
    drops = []
    for f in FILES[MATH]:
        subject, split = f.split("/")[0], f.split("/")[1].split("-")[0]
        for i, r in enumerate(pq.read_table(root / MATH[0].replace("/", "__") / f).to_pylist()):
            if r["level"] not in ("Level 1", "Level 2"):
                continue
            total += 1
            source = f"MATH/{subject}/{split}/{i}/level-{r['level'][-1]}"
            try:
                q = math_question(r["problem"])
                a = math_answer(boxed(r["solution"]), r["problem"])
                if q in seen:
                    raise Drop("same question twice")
                if len(menu.cut(q, "", WORDS)) + len(menu.cut(a, "", WORDS)) + 2 > WINDOW:
                    raise Drop("longer than the models' window")
            except Drop as e:
                reason = str(e)
                dropped.append("notation" if reason.startswith("notation") else
                               "character with no piece" if reason.startswith("character") else reason)
                drops.append(dict(source=source, reason=reason, question=r["problem"]))
                continue
            seen.add(q)
            area = area_of(q, subject)
            rows.append(dict(question=q, answer=a, kind=f"{area}__outside_math_{subject}", area=area, source=source))
            sides.append(dict(source=source, original_question=r["problem"], original_answer=boxed(r["solution"])))
    return rows, sides, total, dropped, drops


def exact(x):
    return Fraction(str(x))


def arithmetic(eq):
    """Value of an SVAMP equation, and the equation in DeepMind's notation."""
    if not re.fullmatch(r"[-+*/(). \d]+", eq):
        raise Drop("equation not plain arithmetic")
    nums = [str(exact(n)) if exact(n).denominator == 1 else number(n) for n in re.findall(r"\d+(?:\.\d+)?", eq)]
    value = eval(re.sub(r"\d+(?:\.\d+)?", lambda m: f"Fraction('{m.group()}')", eq), {"Fraction": Fraction})
    it = iter(nums)
    s = re.sub(r"\d+(?:\.\d+)?", lambda m: next(it), eq)
    s = re.sub(r"\s", "", s)
    s = s[1:-1] if s.startswith("(") and s.endswith(")") else s
    s = re.sub(r"([-+])", r" \1 ", s)
    return value, s, nums


def make_svamp(root):
    rows, bare, sides, dropped, total = [], [], [], [], 0
    drops = []
    for f in FILES[SVAMP]:
        for r in json.loads((root / SVAMP[0].replace("/", "__") / f).read_text()):
            total += 1
            source = f"SVAMP/{f.split('.')[0]}/{r['ID']}"
            body = r["Body"].strip()
            text = body + ("" if body[-1] in ".?!," else ".") + " " + r["Question"].strip()
            try:
                value, eq, nums = arithmetic(r["Equation"])
                if value != exact(r["Answer"]):
                    raise Drop("the equation doesn't give the answer")
                if value.denominator != 1:
                    raise Drop("answer not a whole number")
                q = clean(re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 dollars", text))
            except Drop as e:
                dropped.append(str(e))
                drops.append(dict(source=source, reason=str(e), question=text, equation=r["Equation"], answer=r["Answer"]))
                continue
            a = str(value)
            ops = re.findall(r"(?<=\s)[-+*/](?=\s)", r["Equation"])
            kind = "arithmetic__outside_svamp_" + ({"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}[ops[0]]
                                                  if len(ops) == 1 else "two_step")
            rows.append(dict(question=q, answer=a, kind=kind, area="arithmetic", source=source))
            bare.append(dict(question=f"Calculate {eq}.", answer=a, kind=kind.replace("svamp", "svamp_bare"),
                             area="arithmetic", source=source + "/equation"))
            sides.append(dict(source=source, original_question=text, original_answer=r["Answer"], equation=r["Equation"]))
    return rows, bare, sides, total, dropped, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("downloads", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.downloads)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    rows, sides, total, dropped, drops = make_math(a.downloads)
    report["math_easy"] = write(a.out, "math_easy", rows, sides, total, dropped)
    rows, bare, sides, total, dropped, d2 = make_svamp(a.downloads)
    report["svamp"] = write(a.out, "svamp", rows, sides, total, dropped)
    report["svamp_bare"] = write(a.out, "svamp_bare", bare, [dict(s) for s in sides], total, dropped)
    (a.out / "dropped.jsonl").write_text("".join(json.dumps(d) + "\n" for d in drops + d2))
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
