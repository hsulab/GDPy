"""Reversible exchanges of multiple disjoint particle pairs."""
import numpy as np

from .operator import BaseMCOperator
from gdpx.structures.geometry.multi import (
    validate_fraction, normalise_swap_pairs, select_swap_groups, swap_groups,
)


class MultiSwapOperator(BaseMCOperator):
    name = 'multi_swap'

    def __init__(self, particles=None, fraction=0.33, **kwargs):
        validate_fraction(fraction)
        self.swap_pairs = normalise_swap_pairs(particles)
        super().__init__(**kwargs)
        self.particles = particles
        self.fraction = fraction

    def _propose(self, atoms, rng):
        super()._propose(atoms, rng)
        entries = [(species, np.flatnonzero(atoms.get_tags() == tag))
                   for species, tags in sorted(self._curr_tags_dict.items()) for tag in sorted(tags)]
        pairs = select_swap_groups(entries, self.swap_pairs, self.fraction, rng)
        if not pairs:
            self._extra_info = 'MultiSwap_Skipped'
            return None
        self._transaction.watch(np.concatenate([group for pair in pairs for group in pair]))
        swap_groups(atoms, pairs)
        self._extra_info = f'MultiSwap_{len(pairs)}_pairs'
        return atoms

    def as_dict(self):
        return dict(super().as_dict(), particles=self.particles, fraction=self.fraction)
