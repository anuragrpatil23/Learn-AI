"""Problems from DeepMind's generator (pinned environment, Python 3.8). Runs in rl_env/.venv only.

SETTINGS[kind][level] are the RL zone's levels; FURTHER[kind] are the test settings beyond DeepMind's
extrapolation set. An arithmetic "op" is one +, -, * or /, so n ops means n + 1 numbers. "size" is the
generator's entropy: the total number of random decimal digits spread over a question, roughly.
"""
import hashlib, math, random, sys
from fractions import Fraction
from math import factorial

import numpy as np
import sympy
from mathematics_dataset import example, generate_settings
from mathematics_dataset.modules import arithmetic, comparison, modules, probability as prob, train_test_split
from mathematics_dataset.util import combinatorics, composition, display

EASY, MEDIUM, HARD = (3, 16 / 3), (16 / 3, 23 / 3), (23 / 3, 10)  # DeepMind's thirds of 3 to 10

# arithmetic: (ops, size range). DeepMind: training text 3 to 6 ops; extrapolation 9 to 11 ops, size 10 to 12.
_ARITH = {1: (3, EASY), 2: (4, EASY), 3: (4, MEDIUM), 4: (5, MEDIUM), 5: (5, HARD), 6: (6, HARD),
          7: (7, (8, 10)), 8: (8, (8, 10))}
# sort: (how many numbers, size range). DeepMind: training text 3 to 7 numbers; extrapolation 9 or 10, size 12.
_SORT = {1: (3, EASY), 2: (4, EASY), 3: (5, MEDIUM), 4: (6, HARD), 5: (7, (8, 10)), 6: (8, (8, 10)),
         7: (8, (10, 11.9))}
# probability: (letters picked, largest bag). DeepMind: training text 2 to 4 picked; extrapolation 5; bags to 20.
_PROB = {1: (2, 10), 2: (2, 20), 3: (3, 20), 4: (4, 12), 5: (4, 20)}

SETTINGS = {"arithmetic__add_sub_multiple": _ARITH, "arithmetic__mul_div_multiple": _ARITH,
            "comparison__sort": _SORT, "probability__swr_p_level_set": _PROB, "probability__swr_p_sequence": _PROB}

# Beyond extrapolation: (low, high) of the count, then the size range or the largest bag.
FURTHER = {"arithmetic__add_sub_multiple": ((12, 16), (12, 16)), "arithmetic__mul_div_multiple": ((12, 16), (12, 16)),
           "comparison__sort": ((11, 13), (16, 20)),
           "probability__swr_p_level_set": ((6, 8), 20), "probability__swr_p_sequence": ((6, 8), 20)}

MAX_Q, MAX_A = generate_settings.MAX_QUESTION_LENGTH, generate_settings.MAX_ANSWER_LENGTH  # 160, 30 characters
FURTHER_MAX_Q, FURTHER_MAX_A = 300, 90  # 11 sorted numbers cannot fit in 30; evaluate.py stops an answer at 100 pieces


# sympy also draws from Python's shared random stream, and how much depends on what its cache already holds. So the
# generator gets a stream of its own: then the same seed gives the same problems whatever a process did before.
random = random.Random()
for _name, _module in list(sys.modules.items()):
    if _name.startswith("mathematics_dataset") and hasattr(_module, "random"):
        _module.random = random


def seed_all(*parts):
    text = "|".join(str(p) for p in parts)
    random.seed(text)
    np.random.seed(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))


def key(question):
    """8 bytes standing for a question's exact text; blocked.bin holds these."""
    return hashlib.sha256(question.encode()).digest()[:8]


def _args(size):
    return composition.PreSampleArgs(1, 1, *map(float, size))


# ---- probability, with the answer by formula (DeepMind's own count lists every outcome, 4 to 170 a second)
def _bag(is_train, picked, largest):
    while True:
        distinct = random.randint(1, prob._MAX_DISTINCT_LETTERS)
        low, high = max(distinct, picked), min(largest, distinct * prob._MAX_LETTER_REPEAT)
        if low > high:
            continue
        counts = combinatorics.uniform_positive_integers_with_sum(distinct, random.randint(low, high))
        if is_train is None or train_test_split.is_train(sorted(counts)) == is_train:
            break
    letters = random.sample(prob._LETTERS, distinct)
    everything = [l for l, c in zip(letters, counts) for _ in range(c)]
    random.shuffle(everything)
    if random.choice([False, True]):
        shown = "".join(everything)
    else:
        shown = "{" + ", ".join("{}: {}".format(l, c) for l, c in zip(letters, counts)) + "}"
    return dict(zip(letters, (int(c) for c in counts))), shown


def falling(n, k):
    out = 1
    for i in range(k):
        out *= n - i
    return out


def _probability(which, is_train, picked, largest):
    trivial_ok = random.random() < prob._MAX_FRAC_TRIVIAL_PROB
    while True:
        bag, shown = _bag(is_train, picked, largest)
        letters = list(bag)
        if which == "sequence":
            seq = [random.choice(letters) for _ in range(picked)]
            want = {l: seq.count(l) for l in letters}
            event, orders = "sequence " + "".join(seq), 1
        else:
            counts = combinatorics.uniform_non_negative_integers_with_sum(len(letters), picked)
            want = dict(zip(letters, (int(c) for c in counts)))
            shuffled = list(letters)
            random.shuffle(shuffled)
            event = "picking " + prob._word_series(["{} {}".format(want[l], l) for l in shuffled if want[l]])
            orders = factorial(picked)
            for c in want.values():
                orders //= factorial(c)
        ways = orders
        for l in letters:
            ways *= falling(bag[l], want[l])
        p = Fraction(ways, falling(sum(bag.values()), picked))
        if p not in (0, 1) or trivial_ok:
            break
    described = "{} letters picked without replacement from {}".format(display.StringNumber(picked), shown)
    template = random.choice(["{random_variable_capitalize}. What is prob of {event}?",
                              "{random_variable_capitalize}. Give prob of {event}.",
                              "What is prob of {event} when {random_variable}?",
                              "Calculate prob of {event} when {random_variable}."])
    q = example.question(composition.Context(), template, random_variable=described,
                         random_variable_capitalize=described.capitalize(), event=event)
    return example.Problem(q, p)


# ---- DeepMind's own rule for a list to sort (draw it whole, start again on any repeat), tested without sympy's
# slow sets: the same distribution, several times faster at 7 and 8 numbers
_deepmind_values = comparison._unique_values


def _quick_values(entropy, only_integers=False, count=None):
    if count is None or not only_integers:
        return _deepmind_values(entropy, only_integers=only_integers, count=count)
    for _ in range(1000):
        tops = [int(math.ceil(math.pow(10, e) / 2))
                for e in np.maximum(1, entropy * np.random.dirichlet(np.ones(count)))]
        values = [random.randint(-t, t) for t in tops]  # as number.integer(e, signed=True)
        if len(set(values)) == count:
            return [sympy.Integer(v) for v in values]
    raise ValueError("no distinct list")


comparison._unique_values = _quick_values


# ---- sorting more numbers than DeepMind does: redraw a repeated value, not the whole list
def _distinct_values(entropy, only_integers=False, count=None):
    while True:
        values, seen = [], set()
        for e in np.maximum(1, entropy * np.random.dirichlet(np.ones(count))):
            for _ in range(50):
                v = (comparison.number.integer(e, signed=True) if only_integers
                     else comparison.integer_or_rational_or_decimal(e))
                s = sympy.sympify(v)
                if s not in seen:
                    seen.add(s)
                    values.append(v)
                    break
        if len(values) == count:
            return values


def _sort_further(count, size):
    kept = comparison._unique_values
    comparison._unique_values = _distinct_values
    try:
        return comparison.sort(_args(size), count=count)
    finally:
        comparison._unique_values = kept


# ---- one problem
def _draw(kind, level):
    """level: 1 and up is the RL zone, "further" is our test set."""
    further = level == "further"
    count, size = FURTHER[kind] if further else SETTINGS[kind][level]
    if further:
        count = random.randint(*count)
    if kind == "arithmetic__add_sub_multiple":
        return arithmetic.add_sub_multiple(arithmetic._INT, _args(size), length=count)
    if kind == "arithmetic__mul_div_multiple":
        # as DeepMind: whole or fraction answers in training, whole answers in the longer form
        value = arithmetic._INT if further else arithmetic._INT_OR_RATIONAL
        return arithmetic.mul_div_multiple(value, _args(size), length=count)
    if kind == "comparison__sort":
        return _sort_further(count, size) if further else comparison.sort(_args(size), count=count)
    if kind.startswith("probability__"):
        # the RL zone uses only the bags DeepMind puts in training text, never those kept for its interpolate set
        which = "sequence" if kind.endswith("sequence") else "level_set"
        return _probability(which, None if further else True, count, size)
    raise ValueError("no problems for " + kind)


def sample(draw, max_q=MAX_Q, max_a=MAX_A):
    """One (question, answer) within the length limits, as DeepMind's sample_from_module."""
    while True:
        p = draw()
        q, a = str(p.question), str(p.answer)
        if len(q) <= max_q and len(a) <= max_a:
            return q, a


def zone_problem(kind, level):
    return sample(lambda: _draw(kind, level))


def further_problem(kind):
    return sample(lambda: _draw(kind, "further"), FURTHER_MAX_Q, FURTHER_MAX_A)


def deepmind(split):
    """{kind: function} of DeepMind's own settings: 'interpolate' or 'extrapolate'."""
    made = modules.test() if split == "interpolate" else modules.test_extra()
    return {a + "__" + k: f for a, m in made.items() for k, f in m.items()}
