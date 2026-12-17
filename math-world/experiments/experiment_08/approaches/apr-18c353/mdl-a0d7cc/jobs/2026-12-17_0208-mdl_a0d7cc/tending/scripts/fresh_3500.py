"""Trial: does fresh.check work beside training? Small sums in every wording and spacing, answers worked out exactly."""
import os
from fresh import random_sums, spellings, check
sums = random_sums(40, numbers=(2, 3), digits=(1, 2), ops="+-", seed=1)
check(os.environ["RUN"], 3500, spellings(sums), os.environ["KEYS"])
