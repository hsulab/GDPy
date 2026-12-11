"""Load optional runtimes only at the point of use.

Call import_optional inside calculator creation/evaluation, never at module
scope. Python caches imported modules; no proxy or separate cache is needed.
Use ASE base classes for runtime annotations, or TYPE_CHECKING for concrete
optional types, so registration remains independent of installed runtimes.
"""

from importlib import import_module
from types import ModuleType


def import_optional(module: str, *, package: str, purpose: str) -> ModuleType:
    """Import a runtime, adding context only when its root package is absent.

    Missing transitive dependencies and other import failures are deliberately
    preserved: they indicate a broken installation, not an absent runtime.
    """
    try:
        return import_module(module)
    except ModuleNotFoundError as error:
        if error.name != module.split(".")[0]:
            raise
        raise ModuleNotFoundError(
            f"Install {package} to {purpose}.", name=error.name
        ) from error
