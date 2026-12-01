"""Guard that makes sure code runs inside a virtual environment."""

import os
import sys


def require_virtualenv() -> None:
    """Exit if Python is not running inside a venv.

    Docker images set FC_ALLOW_SYSTEM_PYTHON=1 because the container is already isolated.
    """
    if os.environ.get("FC_ALLOW_SYSTEM_PYTHON") == "1":
        return
    if sys.prefix == sys.base_prefix:
        raise SystemExit(
            "Refusing to run outside a virtual environment. "
            "Create one with `make venv` and activate it first."
        )
