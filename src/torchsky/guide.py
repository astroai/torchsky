"""Version-matched one-page guide to torchsky.

``python -m torchsky.guide`` prints the guide shipped with the installed
version; :func:`text` returns it as a string. Its code blocks are executed by
the test suite against numerical references, so the page tracks the real API.
"""

from __future__ import annotations

import sys
from importlib.resources import files


def text() -> str:
    """Return the guide for the installed torchsky version, as Markdown."""
    from . import __version__

    body = files("torchsky").joinpath("_guide.md").read_text(encoding="utf-8")
    return body.replace("{version}", __version__)


def main(argv: list[str] | None = None) -> int:
    """Print the guide; ``--version`` prints only the version it documents."""
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--version":
        from . import __version__

        print(__version__)
        return 0
    if args:
        print("usage: python -m torchsky.guide [--version]", file=sys.stderr)
        return 2
    sys.stdout.write(text())
    return 0


__all__ = ["main", "text"]

if __name__ == "__main__":
    raise SystemExit(main())
