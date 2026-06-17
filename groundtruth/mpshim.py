"""Typing shim for mpmath.

mpmath 1.4 ships partial annotations on MPContext that omit dynamically
attached members (re, im, eigh, odefun, ...). Import `mp` from here instead of
from mpmath: identical object at runtime, opaque to the type checker.
"""

from typing import Any

from mpmath import mp as _mp

mp: Any = _mp
