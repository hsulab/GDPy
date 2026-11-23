#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import copy
import functools

import numpy as np
from ase import Atoms
from ..core import OffspringCreator
from ase.neighborlist import NeighborList, natural_cutoffs

from gdpx.structures.geometry.bounce import bounce_one_atom
from gdpx.structures.groups import evaluate_group_expression
from gdpx.utils.atoms_tags import get_tags_per_species


class BounceMutation(OffspringCreator):

    def __init__(
        self,
        particles,
        bond_distance_dict,
        neighlist=None,
        direction="",
        bias_ratio=0.8,
        max_disp=2.0,
        repulsion_strength=1.0,
        repulsion_ratio=(0.8, 2.0),
        apply_on_buffer=False,
        num_muts=1,
        use_tags=True,
        rng=None,
    ):
        """"""
        super().__init__(num_muts=num_muts, rng=rng)
        self.descriptor = "BnMutation"
        self.min_inputs = 1

        # The particles that can bounce
        self.particles = particles

        self.apply_on_buffer = apply_on_buffer

        # Bounce parameters
        self.direction = direction
        if self.direction not in ["+x", "-x", "+y", "-y", "+z", "-z", ""]:
            raise Exception(f"{self.__class__.__name__} direction should be one of +x, -x, +y, -y, +z, -z, or empty.")

        self.bias_ratio = bias_ratio
        if not (0.0 < self.bias_ratio <= 1.0):
            raise Exception(f"{self.__class__.__name__} bias_ratio should be between 0.0 and 1.0.")

        self.repulsion_strength = repulsion_strength

        self.max_disp = max_disp

        # Build a neighbour list
        if neighlist is None:
            neighlist = dict(skin=0.0, self_interaction=False, bothways=True)
        self.nlist_prototype = functools.partial(NeighborList, **neighlist)

        self.bond_distance_dict = bond_distance_dict
        from gdpx.structures.geometry.bond_change import _bounds
        self.covalent_ratio = _bounds(repulsion_ratio, 'repulsion_ratio')
        if not 0 < self.covalent_ratio[0] < self.covalent_ratio[1]:
            raise ValueError('repulsion_ratio requires 0 < lower < upper.')

        self.use_tags = use_tags
        if not self.use_tags:
            raise Exception("BounceMutation supports only structure generator with tags.")

        return

    def get_new_individual(self, parents: list[Atoms]):
        """"""
        f = parents[0]

        indi, extra_info = self.mutate(f)
        if indi is None:
            return indi, "mutation: bounce"

        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info["confid"]]

        # finalize_individual, add sub operation descriptor
        indi.info["key_value_pairs"]["origin"] = self.descriptor + "_" + extra_info.split()[0]

        return indi, f"mutation: bounce {extra_info}"

    def mutate(self, atoms: Atoms):
        """Mutate the given atoms.

        The bounce operation will not give a None unless there is no target particle found in the system.

        """
        mutant = copy.deepcopy(atoms)

        # Find a particle to bounce
        if not self.apply_on_buffer:
            # Find particles in the search region that particles have non-zero tags
            identities = get_tags_per_species(mutant)
            valid_identities = {}
            for k, v in identities.items():
                found_substrate = any([x[0] == 0 for x in v])
                if found_substrate:
                    assert len(v) == 1, "We must have only one substrate."
                else:
                    valid_identities[k] = v

            num_particle_types = len(valid_identities.keys())

            valid_atomic_indices = []
            if num_particle_types > 0:
                # Get one particle to bounce
                # TODO: Support only atoms for now, thus, atomic_indices for each tag are extended
                for identity_list in valid_identities.values():
                    for v in identity_list:
                        valid_atomic_indices.extend(v[1])

                num_valid_atomic_indices = len(valid_atomic_indices)
                if num_valid_atomic_indices > 0:
                    particle_index = self.rng.choice(valid_atomic_indices)
                else:
                    particle_index = None
            else:
                num_valid_atomic_indices = 0
                particle_index = None
        else:
            # Find particles in the buffer region (the substrate) by a group expression
            valid_atomic_indices = evaluate_group_expression(mutant, self.particles)
            num_valid_atomic_indices = len(valid_atomic_indices)
            if num_valid_atomic_indices > 0:
                particle_index = self.rng.choice(valid_atomic_indices)
            else:
                num_valid_atomic_indices = 0
                particle_index = None

        if particle_index is not None:
            # Instantiate the neighbour list
            cov_max = self.covalent_ratio[1]
            nlist = self.nlist_prototype(cov_max * np.array(natural_cutoffs(mutant)))

            # bounce the selected particle
            mutant, bounced = bounce_one_atom(
                mutant,
                particle_index,
                bias_mode=(self.direction, self.bias_ratio),
                max_disp=self.max_disp,
                strength=self.repulsion_strength,
                nlist=nlist,
                covalent_ratio=self.covalent_ratio,
                bond_distance_dict=self.bond_distance_dict,
                rng=self.rng,
            )
            # We need revert atoms not in valid_atomic_indices as they are in the substrate.
            for i, prev_pos, _ in bounced:
                if i not in valid_atomic_indices:
                    mutant.positions[i] = prev_pos
            extra_info = f"idx_{particle_index}_from_{num_valid_atomic_indices}"
        else:
            mutant = None
            extra_info = "NoPType"

        return mutant, extra_info


if __name__ == "__main__":
    ...
