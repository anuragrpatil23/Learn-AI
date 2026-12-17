"""Is the 0 of 50 on a bracket squared the model or my judge?"""
import os
from look import at
L = at(os.environ["RUN"], 390000)
for a, b in ((1, 3), (1, 4), (1, -2), (1, 7), (2, 1), (2, -5), (3, 2), (-1, 4), (-3, -1), (5, 2)):
    s = f"({'' if a == 1 else '-' if a == -1 else str(a) + '*'}x {'+' if b > 0 else '-'} {abs(b)})"
    print(f"Expand {s}**2.", (a * a, 2 * a * b, b * b), "->", L.generate(f"Expand {s}**2."), "| as a product:", L.generate(f"Expand {s}*{s}."))
