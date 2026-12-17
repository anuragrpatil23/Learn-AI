#!/bin/bash
# Make rl_env/.venv: DeepMind's generator with the library versions of 2019. Needs uv. Run once per machine.
# On an Apple laptop this is an Intel Python under Rosetta, because numpy 1.17 has no Apple-silicon build.
set -e
cd "$(dirname "$0")"
case "$(uname -s)" in
  Darwin) py=cpython-3.8.20-macos-x86_64 ;;
  *) py=3.8.20 ;;
esac
uv venv -p "$py" .venv
uv pip install -p .venv/bin/python -r requirements.txt
