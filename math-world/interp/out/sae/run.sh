#!/bin/sh
# Every autoencoder, smallest first (run from math-world/).
P="env -u DYLD_LIBRARY_PATH .venv-train/bin/python interp/sae.py"
$P --layers 5 1 8 --mlp 2048 4096 --resid 1024 4096
$P --layers 5 --mlp 4096 --resid --control shuffle
$P --layers 5 --mlp 4096 --resid --control rotate
$P --layers 5 1 8 --mlp 8192 --resid 8192
