import os, sys
sys.path.insert(0, os.environ["RUN"])
from judge4 import judge4
judge4(os.environ["RUN"], 300000, os.environ["KEYS"])
