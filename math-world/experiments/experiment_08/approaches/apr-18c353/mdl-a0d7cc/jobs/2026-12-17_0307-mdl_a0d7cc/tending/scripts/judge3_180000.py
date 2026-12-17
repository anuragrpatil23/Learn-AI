import os, sys
sys.path.insert(0, os.environ["RUN"])
from judge3 import judge3
judge3(os.environ["RUN"], 180000, os.environ["KEYS"])
