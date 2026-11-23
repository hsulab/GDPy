#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import copy
import itertools

import numpy as np
from ase import Atoms
from ..core import OffspringCreator

from gdpx.structures.geometry.swap import swap_particles_by_step
from gdpx.utils.atoms_tags import get_tags_per_species


class SwapMutation(OffspringCreator):

    supports_fragment_preservation = True

    def __init__(
        self,
        bond_distance_dict,
        particles=None,
        swap_ratio=0.33,
        covalent_ratio=[0.8, 2.0],
        num_muts=1,
        use_tags=True,
        rng=None,
    ):
        """"""
        super().__init__(num_muts=num_muts, rng=rng)
        self.descriptor = "SwMutation"
        self.min_inputs = 1

        self.bond_distance_dict = bond_distance_dict
        self.covalent_ratio = covalent_ratio

        if particles is not None:
            if isinstance(particles, list):
                if isinstance(particles[0], list):
                    swap_pairs = particles
                else:
                    num_particles = len(particles)
                    if num_particles <= 1:
                        raise Exception(f"At least two particles but got `{particles}`.")
                    swap_pairs = [[particles[i], particles[j]] for i in range(num_particles) for j in range(i+1, num_particles)]
                self.swap_pairs = [tuple(sorted(p)) for p in swap_pairs]
            else:
                raise Exception(f"Invalid input for particles `{particles}`.")
        else:
            self.swap_pairs = None

        self.swap_ratio = swap_ratio

        self.use_tags = use_tags
        if not self.use_tags:
            raise Exception("SwapMutation supports only structure generator with tags.")

        return

    def get_new_individual(self, parents: list[Atoms]):
        """"""
        f = parents[0]

        indi, extra_info = self.mutate(f)
        if indi is None:
            return indi, "mutation: swap"

        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info["confid"]]

        # finalize_individual, add sub operation descriptor
        indi.info["key_value_pairs"]["origin"] = (
            self.descriptor + "_" + extra_info.split()[0]
        )

        return indi, f"mutation: swap {extra_info}"

    def mutate(self, atoms: Atoms):
        """"""
        mutant = copy.deepcopy(atoms)

        # Find valid particles to swap
        identities = get_tags_per_species(mutant)
        valid_identities = {}
        for k, v in identities.items():
            found_substrate = any([x[0] == 0 for x in v])
            if found_substrate:
                assert len(v) == 1, "We must have only one substrate."
            else:
                valid_identities[k] = v

        num_particle_types = len(valid_identities.keys())

        if num_particle_types > 1:
            # Ignore bond pairs in the substrate if any 
            # and those in particles if they are molcules
            atomic_indices_groups = []
            for identity_list in identities.values():
                # add groups with more than one atoms, 
                # which include both the substrate and molecules
                for v in identity_list:
                    if len(v[1]) > 1:
                        atomic_indices_groups.append(v[1])
            
            intra_bond_pairs = []
            for atomic_indices in atomic_indices_groups:
                intra_bond_pairs.extend(
                    list(itertools.permutations(atomic_indices, 2))
                )

            # Compute number of swaps and make sure we have at least one swap
            num_particle_avg = np.average([len(v) for v in valid_identities.values()])
            num_swaps = int(num_particle_avg*self.swap_ratio)
            if num_swaps == 0:
                num_swaps = 1

            # Perform swap
            mutant, extra_info = swap_particles_by_step(
                mutant,
                identities=valid_identities,
                num_swaps=num_swaps,
                check_distances=not getattr(self, 'skip_distance_check', False),
                bond_distance_dict=self.bond_distance_dict,
                covalent_ratio=self.covalent_ratio,
                intra_bond_pairs=intra_bond_pairs,
                swap_pairs=self.swap_pairs,
                rng=self.rng,
            )
        else:
            mutant, extra_info = None, "NoTwoPType"

        return mutant, extra_info


if __name__ == "__main__":
    ...
