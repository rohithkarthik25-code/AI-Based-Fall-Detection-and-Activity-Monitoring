"""
Backward-compatible root entrypoint for the FastAPI web server.
Canonical implementation lives in `src/web/web_server.py`.
"""

from __future__ import annotations

import sys

from src.web import web_server as _impl

if __name__ == "__main__":
    _impl.cli_main()
else:
    sys.modules[__name__] = _impl
