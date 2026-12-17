import os, sys
sys.path.insert(0, os.environ["RUN"])
from judge2 import judge2
judge2(os.environ["RUN"], 60000, os.environ["KEYS"])
