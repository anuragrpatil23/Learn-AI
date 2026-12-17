"""Trial: about 100,000 sums from DeepMind's generator, level 2 (4 or 5 numbers). Answers are the generator's."""
import os, time
t = time.time()
from pools import zone, save, longest_numbers
longest = longest_numbers(os.environ["DATA"])
print(f"longest_numbers {time.time() - t:.0f} s", flush=True)
items = zone("arithmetic__add_sub_multiple", 2, 100_000, seed=20261217)
print(f"made {len(items)} at {time.time() - t:.0f} s", flush=True)
note = save(os.environ["RUN"], "sums_level2", items, os.environ["KEYS"], "trial: does a pool made beside training load and get read", longest)
print(note, f"saved at {time.time() - t:.0f} s", flush=True)
