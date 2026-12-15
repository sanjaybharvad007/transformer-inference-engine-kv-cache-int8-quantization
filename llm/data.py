"""Training text: the source code of the Python standard library that is
already on this machine. Nothing is downloaded and the text is not stored
in the repository."""
import pathlib
import sysconfig

import numpy as np

LIMIT = 3_000_000  # characters


def corpus(limit=LIMIT):
    """Concatenate standard-library .py files in sorted order, ASCII only."""
    root = pathlib.Path(sysconfig.get_paths()["stdlib"])
    parts, size = [], 0
    for path in sorted(root.glob("*.py")):
        try:
            text = path.read_text(encoding="ascii")
        except (UnicodeDecodeError, OSError):
            continue
        parts.append(text)
        size += len(text)
        if size >= limit:
            break
    return "".join(parts)[:limit]
