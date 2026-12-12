"""Cloudex local text inference and adapter training."""

__all__ = ["Engine", "Result", "load_local"]


def __getattr__(name):
    # Keep Studio startup and Hub browsing independent of the ML runtime.
    if name in __all__:
        from .engine import Engine, Result
        from .models import load_local

        globals().update(Engine=Engine, Result=Result, load_local=load_local)
        return globals()[name]
    raise AttributeError(name)
