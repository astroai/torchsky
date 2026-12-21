"""Checkpoints of a running sky fit: the fit saves its state every few minutes and a new run of the same fit resumes from it.

A fit of many exposures runs for hours, and a lost node loses everything since its start. With a checkpoint file, ``fit`` writes the whole
state of the main fit (operator, per-exposure terms, every box's sky, the optimisers, the random streams, the box schedule, the bright-patch
strata, the step counter and the time spent) every ``checkpoint_every_min`` minutes and once more at its end. A run that finds the file
(and whose exposures and settings give the same fingerprint) skips the registration and continues the main fit from the saved step; if the
saved fit had ended, it goes straight to the held-out stage. On the CPU the resumed fit equals the uninterrupted one bit for bit.

The file holds tensors, strings and numbers only (the reports and random-stream states as JSON text), so ``torch.load`` reads it with
``weights_only=True``. It is replaced atomically (written beside it, then renamed): a crash while saving leaves the previous checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import torch

VERSION = 1


def _plain(x: Any) -> Any:
    """JSON-safe copy (numpy and torch scalars to Python numbers, tuples to lists, keys to strings)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return x.tolist()
    return x


def fingerprint(exps, cfg) -> str:
    """Identity of a fit for resuming: its cuts (exposure id, box, split, filter, name, valid pixels) and every setting except the
    checkpoint's own and the device. A checkpoint whose fingerprint differs is refused."""
    cuts = [
        [
            int(e.eid),
            int(e.tile),
            str(e.split),
            int(e.filt),
            str(getattr(e, "name", "")),
            int(e.hostv("valid").sum()),
        ]
        for e in exps
    ]
    skip = {"checkpoint_every_min", "device"}
    settings = {k: _plain(v) for k, v in sorted(vars(cfg).items()) if k not in skip}
    blob = json.dumps({"cuts": cuts, "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def save(path: str | os.PathLike, state: dict) -> None:
    """Atomic write: ``path`` is replaced only once the new file is complete."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path: str | os.PathLike, fp: str) -> dict | None:
    """The checkpoint at ``path``, or None when there is none. Raises ValueError when it is of another fit or another format."""
    path = os.fspath(path)
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("version") != VERSION:
        raise ValueError(
            f"checkpoint {path} has format {ck.get('version')!r}, this torchsky reads {VERSION}"
        )
    if ck.get("fingerprint") != fp:
        raise ValueError(
            f"checkpoint {path} belongs to another fit (different exposures or settings); remove it or give another path"
        )
    return ck


def dumps(x: Any) -> str:
    return json.dumps(_plain(x))


def loads(s: str) -> Any:
    return json.loads(s)
