"""Work out the answer again from the question's text alone, without the generator's code. Returns the answer
as text in the dataset's style, so it can be compared exactly. Factoring and root questions use sympy."""
import math, re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

NUM = r"-?\d+(?:\.\d+)?(?:/\d+)?"
COUNT = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}


def frac(s):
    top, _, bottom = s.partition("/")
    return Fraction(top) / Fraction(bottom or 1)


def arithmetic(q):
    body = re.sub(r"^(What is the value of|What is|Evaluate|Calculate) ", "", q).rstrip("?.")
    assert re.fullmatch(r"[\d+\-*/(). ]+", body), q
    return str(eval(re.sub(r"\d+", lambda m: "Fraction(%s)" % m.group(), body), {"Fraction": Fraction}))


def sort(q):
    body = re.sub(r"^(Sort|Put) ", "", q)
    body, _, order = body.partition(" in ")
    items = body.rstrip(".").split(", ")
    return ", ".join(sorted(items, key=frac, reverse=order.startswith(("desc", "decr"))))


def choices(q):
    """The listed values, and how to name one of them in the answer."""
    if "(a)" in q:
        pairs = re.findall(r"\(([a-z])\) (%s)" % NUM, q)
        return [v for _, v in pairs], [l for l, _ in pairs]
    items = q.split(" in ", 1)[1].rstrip("?").split(", ")
    return items, items


def kth(q):
    m = re.search(r"the (?:(\w+) )?(biggest|smallest) value", q)
    values, names = choices(q)
    order = sorted(range(len(values)), key=lambda i: frac(values[i]), reverse=m.group(2) == "biggest")
    return names[order[ORD[m.group(1) or "first"] - 1]]


def closest(q):
    target = frac(re.search(r"(?:closest|nearest) to (%s)" % NUM, q).group(1))
    values, names = choices(q)
    return names[min(range(len(values)), key=lambda i: abs(frac(values[i]) - target))]


def probability(q):
    n = COUNT[re.search(r"(\w+) letters picked", q).group(1).lower()]
    bag = re.search(r"replacement from (\{.*?\}|[a-z]+)", q).group(1)
    have = (Counter({l: int(c) for l, c in re.findall(r"([a-z]): (\d+)", bag)}) if bag[0] == "{" else Counter(bag))
    total = sum(have.values())
    m = re.search(r"sequence ([a-z]+)", q)
    if m:  # one letter after another
        p = Fraction(1)
        for l in m.group(1):
            p *= Fraction(have[l], total)
            have[l] -= 1
            total -= 1
        assert len(m.group(1)) == n
    else:  # ways to choose each letter's share, over ways to choose n
        want = {l: int(c) for c, l in re.findall(r"(\d+) ([a-z])\b", re.search(r"picking (.*)", q).group(1))}
        assert sum(want.values()) == n, q
        ways = 1
        for l, c in want.items():
            ways *= math.factorial(have[l]) // math.factorial(c) // math.factorial(have[l] - c) if c <= have[l] else 0
        p = Fraction(ways, math.factorial(total) // math.factorial(n) // math.factorial(total - n))
    return str(p)


WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
UNITS = {"integer": 0, "whole number": 0, "ten": 1, "one hundred": 2, "one thousand": 3, "ten thousand": 4,
         "one hundred thousand": 5, "one million": 6}


def rounding(q):
    m = re.search(r"(?:Round|What is) (%s)(?: rounded)? to (.*?)[.?]$" % NUM, q)
    value, to = Decimal(m.group(1)), m.group(2)
    d = re.match(r"(\w+) (?:decimal places?|dps?)$", to)
    if d:
        places = int(d.group(1)) if d.group(1).isdigit() else WORDS[d.group(1)]
    else:
        unit = to.replace("the nearest ", "")
        places = -UNITS[unit] if unit in UNITS else -(len(unit) - 1)
        assert unit in UNITS or re.fullmatch("10*", unit), q
    r = value.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    s = format(r, "f")
    s = s.rstrip("0").rstrip(".") if "." in s else s
    return "0" if s == "-0" else s


def roots(q, answer):
    """True if the answer is right: the factored form multiplies out and is fully factored, or the roots are all the roots."""
    import sympy
    if q.startswith("Factor"):
        text = q[len("Factor "):].rstrip(".")
        left, right = sympy.sympify(text), sympy.sympify(answer)
        x = list(left.free_symbols)[0]
        return sympy.expand(left - right) == 0 and sympy.degree(left, x) >= 1 and str(sympy.factor(left)) == answer
    eq = re.search(r"(?:Let |Suppose |Solve | that | in )([-+*/()\da-z ]*?) = 0", q).group(1)
    left = sympy.sympify(eq)
    x = list(left.free_symbols)[0]
    found = sympy.roots(sympy.Poly(left, x))
    return ", ".join(str(r) for r in sorted(r for r in found if r.is_rational)) == answer


def right(kind, q, a):
    if kind.startswith("arithmetic__"):
        return arithmetic(q) == a
    if kind.startswith("comparison__sort"):
        return sort(q) == a
    if kind.startswith("comparison__kth"):
        return kth(q) == a
    if kind.startswith("comparison__closest"):
        return closest(q) == a
    if kind.startswith("probability__"):
        return probability(q) == a
    if kind.startswith("numbers__round"):
        return rounding(q) == a
    return roots(q, a)
