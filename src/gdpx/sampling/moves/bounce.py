#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import functools
from typing import Optional

import numpy as np
from ase import Atoms
from ase.formula import Formula
from ase.neighborlist import NeighborList, natural_cutoffs

from gdpx.structures.geometry.bounce import bounce_one_atom

from gdpx.sampling.moves.operator import BaseMCOperator


class BounceOperator(BaseMCOperator):

    name: str = "bounce"

    def __init__(
        self,
        particles: Optional[list[str]] = None,
        direction: str = "",
        bias_ratio: float = 0.8,
        max_disp: float = 2.0,
        repulsion_strength: float = 1.0,
        repulsion_ratio=(0.8, 2.0),
        *args,
        **kwargs,
    ):
        """"""
        super().__init__(*args, **kwargs)

        self.particles = particles
        for ptype in self.particles or []:
            formula = Formula(ptype)
            if sum(formula.count().values()) != 1:
                raise Exception(f"Bounce only works for a single atom instead of `{ptype}`.")

        self.direction = direction
        if self.direction not in ["+x", "-x", "+y", "-y", "+z", "-z"]:
            raise Exception(f"{self.__class__.__name__} direction should be one of +x, -x, +y, -y, +z, -z.")

        self.bias_ratio = bias_ratio
        if not (0.0 < self.bias_ratio <= 1.0):
            raise Exception(f"{self.__class__.__name__} bias_ratio should be between 0.0 and 1.0.")

        from gdpx.structures.geometry.bond_change import _bounds
        self.repulsion_ratio = _bounds(repulsion_ratio, 'repulsion_ratio')
        if not 0 < self.repulsion_ratio[0] < self.repulsion_ratio[1]:
            raise ValueError('repulsion_ratio requires 0 < lower < upper.')
        self.repulsion_strength = repulsion_strength

        self.max_disp = max_disp

        self.nlist_prototype = functools.partial(NeighborList, skin=0.0, self_interaction=False, bothways=True)

        return

    def _propose(self, atoms: Atoms, rng: np.random.Generator = np.random.default_rng()) -> Optional[Atoms]:
        """"""
        # Check species in the region
        super()._propose(atoms, rng)
        self._extra_info = "-"

        # We need covalent bond distanes for neighbour check
        assert hasattr(self, "bond_distance_dict")

        # Use the reference to avoid copying?
        self._atoms = atoms
        new_atoms = atoms

        # Check if the particles are in the atoms
        particles = self.particles
        if particles is None:
            particles = [species for species in self._curr_tags_dict
                         if sum(Formula(species).count().values()) == 1]
        particle_indices = self._select_species(atoms, particles, rng=rng)
        if len(particle_indices) == 0:
            # Skip if no particles found
            self._extra_info = "Bounce_Skipped"
            return None

        # Initialise the neighbor list
        nlist = self.nlist_prototype(self.repulsion_ratio[1] * np.array(natural_cutoffs(new_atoms)))

        # Find tag atoms
        particle = new_atoms[particle_indices]
        assert isinstance(particle, Atoms)
        self._extra_info = f"Bounce({self.direction})_{particle.get_chemical_formula()}_{particle_indices}"

        # Bounce the particle
        atom_index = particle_indices[0]
        new_atoms, bounced = bounce_one_atom(
            new_atoms,
            atom_index,
            bias_mode=(self.direction, self.bias_ratio),
            max_disp=self.max_disp,
            strength=self.repulsion_strength,
            nlist=nlist,
            covalent_ratio=self.repulsion_ratio,
            bond_distance_dict=self.bond_distance_dict,  # type: ignore
            rng=rng,
            before_move=self._transaction.watch,
        )
        bounced_vec = bounced[0][2] - bounced[0][1]
        self._print(self.indent + f"bounced atom {atom_index} by " + ("{:>.4f} " * 3).format(*bounced_vec))

        # Save state for revert
        picked_indices = [b[0] for b in bounced]
        before_positions = np.array([b[1] for b in bounced])
        self._state = {
            "picked_indices": picked_indices,
            "before_positions": np.array(before_positions),
        }

        return new_atoms


    def as_dict(self) -> dict:
        """"""
        params = super().as_dict()
        params["particles"] = self.particles
        params["direction"] = self.direction
        params["max_disp"] = self.max_disp
        params["bias_ratio"] = self.bias_ratio
        params["repulsion_ratio"] = self.repulsion_ratio
        params["repulsion_strength"] = self.repulsion_strength

        return params

    def __repr__(self) -> str:
        """"""
        content = f"@Modifier {self.__class__.__name__}\n"
        content += f"temperature {self.temperature} [K] pressure {self.pressure} [bar]\n"
        content += "covalent ratio: \n"
        content += f"  min: {self.covalent_min} max: {self.covalent_max}\n"
        content += f"direction: {self.direction}\n"
        content += f"max disp: {self.max_disp}\n"
        content += f"particles: \n"
        content += f"  {self.particles}\n"

        # add indent
        content = self.indent + content.replace("\n", "\n" + self.indent)

        return content


if __name__ == "__main__":
    ...
