"""Shortest training questions of the weakest kinds, and what the step 390,000 model writes for small plain cases."""
import os, time
from pools import training_rows
from look import at
L = at(os.environ["RUN"], 390000)
for k in ("arithmetic__simplify_surd", "polynomials__simplify_power", "numbers__list_prime_factors"):
    rows = sorted(training_rows(os.environ["DATA"], k, 8_000, 3), key=lambda q: len(q[0])); print("##", k)
    for q, a in rows[:300:15] + rows[1000:4000:600]: print("  ", q, "->", a, "| model:", L.generate(q))
for q in ("Simplify sqrt(50).", "Simplify sqrt(12).", "Simplify (sqrt(2) + 3)**2.", "Simplify sqrt(2)*sqrt(6).", "Expand (x + 3)*(x + 3).", "Expand (x + 3)**2.", "Expand (2*x - 5)*(2*x - 5).", "Simplify (x**2)**3 assuming x is positive.", "Simplify x**(1/2)*x**3 assuming x is positive.", "List the prime factors of 391.", "List the prime factors of 2310.", "What is (3 + 4)**2?", "Let x = 5. What is x**2?"): print(q, "->", L.generate(q))
