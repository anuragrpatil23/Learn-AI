"""By hand at step 450,000: three brackets (practised), four brackets and a fourth power (never), three roots (never), prime factors."""
import os
from look import at
L = at(os.environ["RUN"], 450000)
for q in ("Expand (x + 2)**3.", "Expand (2*x - 1)**3.", "Expand (x + 1)*(x + 2)*(x + 3).", "Expand (3*k - 2)*(k + 4)*(k - 1).", "Expand (x + 1)**4.", "Expand (x + 1)*(x + 2)*(x - 1)*(x + 3).", "Simplify sqrt(2)*sqrt(3)*sqrt(6).", "Simplify sqrt(2)*sqrt(5)*sqrt(10).", "List the prime factors of 7105.", "List the prime factors of 6996.", "List the prime factors of 15842."): print(q, "->", L.generate(q))
