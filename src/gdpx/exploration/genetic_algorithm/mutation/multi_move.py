from gdpx.structures.roles import operator_mask
"""Multi-particle translations using the same geometry as basin hopping."""
import numpy as np
from ase.constraints import FixAtoms

from ..core import OffspringCreator
from gdpx.structures.geometry.multi import (
    validate_fraction, validate_max_disp, select_moving_groups, move_groups,
)


def particle_entries(atoms, use_tags):
    fixed = {int(i) for constraint in atoms.constraints if isinstance(constraint, FixAtoms)
             for i in constraint.get_indices()}
    tags = atoms.get_tags()
    mobile = np.flatnonzero(operator_mask(atoms))
    groups = [np.flatnonzero(tags == tag) for tag in sorted(set(tags[mobile]))] if use_tags else [[i] for i in mobile]
    return [(atoms[group].get_chemical_formula(), np.asarray(group)) for group in groups
            if not fixed.intersection(group)]


class MultiMoveMutation(OffspringCreator):
    descriptor = 'MultiMoveMutation'
    min_inputs = 1
    supports_fragment_preservation = True
    fragment_mode_configurable = True

    def __init__(self, max_disp=0.8, fraction=0.4, particles=None,
                 use_tags=False, verbose=False, rng=None):
        super().__init__(verbose=verbose, rng=rng)
        validate_max_disp(max_disp)
        validate_fraction(fraction)
        self.max_disp, self.fraction = max_disp, fraction
        self.particles, self.use_tags = particles, use_tags

    def mutate(self, atoms):
        groups = [group for species, group in particle_entries(atoms, self.use_tags)
                  if self.particles is None or species in self.particles]
        selected = select_moving_groups(groups, self.fraction, self.rng)
        if not selected:
            return None
        child = atoms.copy()
        move_groups(child, selected, self.max_disp, self.rng)
        return child

    def get_new_individual(self, parents):
        child = self.mutate(parents[0])
        if child is None:
            return None, 'mutation: multi_move'
        child = self.initialize_individual(parents[0], child)
        child.info['data']['parents'] = [parents[0].info['confid']]
        return self.finalize_individual(child), 'mutation: multi_move'
