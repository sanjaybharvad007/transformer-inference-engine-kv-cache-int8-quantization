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


class Vocab:
    """Character-level vocabulary."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i for i, c in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return np.array([self.index[c] for c in text if c in self.index], np.int32)

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)


def load(limit=LIMIT):
    """Return (vocab, train ids, validation ids): the last tenth is held out."""
    text = corpus(limit)
    vocab = Vocab(sorted(set(text)))
    ids = vocab.encode(text)
    cut = int(0.9 * len(ids))
    return vocab, ids[:cut], ids[cut:]
