import os, sys
sys.path.insert(0, os.environ["RUN"])
from judge5 import judge5
judge5(os.environ["RUN"], 360000, os.environ["KEYS"])
