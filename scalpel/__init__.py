"""Scalpel: Weight-Space Programming of trained PyTorch models."""
__version__ = '2.0.0'

from .errors import ScalpelError  # noqa: E402,F401
from .session import Session  # noqa: E402,F401
from .tools import dispatch, TOOLS  # noqa: E402,F401
