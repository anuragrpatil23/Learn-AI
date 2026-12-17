"""Does the judge work? On the last speed check's weights, written to that run's folder, not this one's."""
import os, sys
sys.path.insert(0, os.environ["RUN"])
from judge import judge
judge(os.environ["RUN"].replace("tended-30m-1", "tend-trial-3"), 10000, os.environ["KEYS"])
