"""The copies of the diagram file description in registry/ must equal Thinking Space's, and the run pictures on
this machine must match them. Each test skips when what it needs is not here (a cluster checkout has no
../Thinking-Space and no run folders)."""
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
LEARN_AI = HERE.parent
SOURCE = LEARN_AI.parent / "Thinking-Space" / "scripts" / "diagram_formats.py"


@pytest.mark.skipif(not SOURCE.exists(), reason="no ../Thinking-Space checkout beside Learn-AI")
def test_registry_copies_match_thinking_space():
    r = subprocess.run([sys.executable, str(SOURCE), "copy", str(LEARN_AI / "registry"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


PICTURES = sorted(p for p in (HERE / "data" / "runs").glob("*/picture") if p.is_dir())


@pytest.mark.skipif(not PICTURES, reason="no run pictures on this machine")
@pytest.mark.parametrize("picture", PICTURES, ids=lambda p: p.parent.name)
def test_run_picture_matches_description(picture):
    r = subprocess.run([sys.executable, str(LEARN_AI / "registry" / "diagram_formats.py"), "folder", str(picture)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
