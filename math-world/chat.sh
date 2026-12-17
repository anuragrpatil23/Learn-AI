#!/bin/sh
# Start the maths chat (chat.py). DYLD_LIBRARY_PATH is cleared because ~/.zshrc points it at
# Homebrew's lib folder, which holds Homebrew's own PyTorch; with it set, that libtorch_python
# loads in place of the environment's and the import fails.
cd "$(dirname "$0")" && exec env -u DYLD_LIBRARY_PATH .venv-chat/bin/python chat.py "$@"
