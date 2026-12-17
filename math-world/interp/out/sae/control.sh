#!/bin/sh
# The two controls on layer 5's neurons (run from math-world/).
for c in shuffle rotate; do env -u DYLD_LIBRARY_PATH .venv-train/bin/python interp/sae.py --layers 5 --mlp 4096 --resid --control $c; done
