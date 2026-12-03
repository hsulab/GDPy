"""Stable materialization targets shared by providers and executors."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .specs import Artifact


@dataclass(frozen=True)
class AseCalculatorMaterialization:
    calculator: Any
    artifacts: Sequence[Artifact] = ()


@runtime_checkable
class LammpsModifier(Protocol):
    """Render a native modifier after atom groups have been defined."""

    def get_lammps_commands(self, atoms, *, fix_id: str, units: str, constraint) -> Sequence[str]:
        ...


@dataclass(frozen=True)
class LammpsPotentialMaterialization:
    commands: Sequence[str]
    artifacts: Sequence[Artifact] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    calculator: Any = None
    modifiers: Sequence[LammpsModifier] = ()


@dataclass(frozen=True)
class NativeInputMaterialization:
    provider: str
    parameters: Mapping[str, Any]
    artifacts: Sequence[Artifact] = ()

