"""Optional Torchsky native accelerator loading.

The C++ extension is an accelerator: every native path has a torch fallback
that gives the same results. A source tree without a native build uses the
fallback silently. An extension that is installed but fails to load (for
example one built by a host compiler that links a newer C library than the one
a conda or Pixi Python runs on) warns instead, since the fallback is slower and
the failure is a broken install, not a choice. ``TORCHSKY_DISABLE_CPP=1``
disables the extension without a warning.
"""

from __future__ import annotations

import importlib.util
import os
import warnings

#: Why the installed extension failed to load (None if it loaded, is
#: disabled, or is not built).
load_error: ImportError | None = None

if os.environ.get("TORCHSKY_DISABLE_CPP", "0") == "1":
    cpp = None
else:
    # The extension itself is torch-free; torch is imported first because
    # loading it registers the torch.ops.torchsky operators.
    import torch  # noqa: F401

    try:
        from . import _cpp as cpp
    except ImportError as exc:
        cpp = None
        if importlib.util.find_spec(f"{__package__}._cpp_ext") is not None:
            load_error = exc
            warnings.warn(
                f"torchsky's native extension is installed but failed to load "
                f"({exc}); torchsky falls back to its torch paths, which give "
                f"the same results more slowly. Rebuild torchsky with a "
                f"compiler that targets this Python's C library, or set "
                f"TORCHSKY_DISABLE_CPP=1 to use the torch paths without this "
                f"warning.",
                RuntimeWarning,
                stacklevel=2,
            )
