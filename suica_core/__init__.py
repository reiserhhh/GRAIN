"""Legacy implementation namespace for the GRAIN analysis method.

New code should import :mod:`grain_core`. This namespace remains available so
frozen experiments and previously published commands stay reproducible.
"""

from contextvars import ContextVar

# Both import namespaces must see the same override in a research notebook.
_engine_override = ContextVar("grain_backend", default=None)
__version__ = "1.1.1"
