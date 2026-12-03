"""Structured, repulsive planar wall modifiers for native LAMMPS runs."""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
from ase.calculators.lammps import unitconvert

from gdpx.structures.groups import evaluate_constraint_expression
from ..capabilities import CapabilityKind
from ..errors import ProviderConfigurationError
from ..provider import Provider


@dataclass(frozen=True)
class HarmonicWall:
    """E = strength * (distance - cutoff)^2 inside the wall's cutoff.

    Public distances are Angstrom and strength is eV/Angstrom^2. Coordinates
    refer to a fixed plane in an axis-aligned, orthorhombic simulation cell.
    """

    face: str
    position: float
    strength: float
    cutoff: float
    group: str = "all"
    allow_periodic: bool = False

    def __post_init__(self):
        if self.face not in ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi"):
            raise ProviderConfigurationError("Wall face must be xlo, xhi, ylo, yhi, zlo, or zhi.")
        if self.group not in ("all", "mobile", "frozen"):
            raise ProviderConfigurationError("Wall group must be all, mobile, or frozen.")
        if not isinstance(self.allow_periodic, bool):
            raise ProviderConfigurationError("Wall allow_periodic must be a boolean.")
        for name in ("position", "strength", "cutoff"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ProviderConfigurationError(f"Wall {name} must be a finite number.")
            if name != "position" and value <= 0:
                raise ProviderConfigurationError(f"Wall {name} must be positive.")

    def get_lammps_commands(self, atoms, *, fix_id, units, constraint):
        if units not in ("metal", "real"):
            raise ProviderConfigurationError("Wall modifier currently supports LAMMPS metal and real units.")
        cell = np.asarray(atoms.cell)
        if not np.allclose(cell, np.diag(np.diag(cell)), atol=1e-10, rtol=0) or np.any(np.diag(cell) <= 0):
            raise ProviderConfigurationError("Wall modifier requires an axis-aligned orthorhombic cell.")
        axis = "xyz".index(self.face[0])
        if atoms.pbc[axis] and not self.allow_periodic:
            raise ProviderConfigurationError("Wall axis is periodic; set allow_periodic: true explicitly.")
        if atoms.pbc[axis] and not 0 < self.position < cell[axis, axis]:
            raise ProviderConfigurationError("A periodic wall must lie strictly inside the simulation cell.")
        if self.group == "all":
            indices = list(range(len(atoms)))
        else:
            mobile, frozen = evaluate_constraint_expression(atoms, constraint)
            indices = mobile if self.group == "mobile" else frozen
        if not indices:
            raise ProviderConfigurationError(f"Wall group {self.group!r} contains no atoms.")
        # Use the periodic image written to the LAMMPS data file.
        positions = atoms.get_positions(wrap=True)[indices, axis]
        distance = self.position - positions if self.face.endswith("hi") else positions - self.position
        if np.any(distance <= 1e-10):
            raise ProviderConfigurationError(f"Wall group has atoms on or beyond the {self.face} wall at {self.position} A.")
        length = unitconvert.convert(1.0, "distance", "ASE", units)
        energy = unitconvert.convert(1.0, "energy", "ASE", units)
        position = self.position * length
        strength = self.strength * energy / length**2
        cutoff = self.cutoff * length
        periodic = "yes" if self.allow_periodic else "no"
        return (
            f"fix {fix_id} {self.group} wall/harmonic {self.face} {position:.16g} "
            f"{strength:.16g} 0.0 {cutoff:.16g} units box pbc {periodic}",
            f"fix_modify {fix_id} energy yes",
        )


@dataclass(frozen=True)
class HarmonicWallFactory:
    backend: str = "lammps"

    def create(self, parameters, **context):
        allowed = {"face", "position", "strength", "cutoff", "group", "allow_periodic"}
        unknown = set(parameters) - allowed
        missing = {"face", "position", "strength", "cutoff"} - set(parameters)
        if unknown:
            raise ProviderConfigurationError(f"Unknown wall parameters: {', '.join(sorted(unknown))}.")
        if missing:
            raise ProviderConfigurationError(f"Missing wall parameters: {', '.join(sorted(missing))}.")
        return HarmonicWall(**parameters)


WALL_PROVIDER = Provider(
    name="wall",
    version="1",
    capabilities={CapabilityKind.MODIFIER: {"harmonic": HarmonicWallFactory()}},
)
