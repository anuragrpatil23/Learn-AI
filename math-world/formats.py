"""Every picture file is checked against the one description of the diagram file formats before it is written.

The description and its checker live in Thinking Space (docs/contracts/diagram-formats.schema.json,
scripts/diagram_formats.py); Learn-AI keeps copies in registry/, written only by
`python3 ../Thinking-Space/scripts/diagram_formats.py copy registry`, never by hand. A file that does not match
stops the writer, so a format drift fails here before a page breaks.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "registry"))
from diagram_formats import validate  # noqa: E402


def checked(kind, doc):
    problems = validate(kind, doc)
    if problems:
        raise ValueError(f"{kind} does not match the diagram description: "
                         + "; ".join(f"{where}: {what}" for where, what in problems[:10]))
    return doc


def write_json(kind, doc, path, **kw):
    """Check, then write compact JSON; NaN and infinity are refused (they are not JSON)."""
    checked(kind, doc)
    pathlib.Path(path).write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False, **kw))
