"""Reversible multi-particle translations."""
import numpy as np

from .operator import BaseMCOperator
from gdpx.structures.geometry.multi import (
    validate_fraction, validate_max_disp, select_moving_groups, move_groups,
)


class MultiMoveOperator(BaseMCOperator):
    name = 'multi_move'

    def __init__(self, particles=None, max_disp=0.8, fraction=0.4, **kwargs):
        validate_max_disp(max_disp)
        validate_fraction(fraction)
        super().__init__(**kwargs)
        self.particles = particles
        self.max_disp = max_disp
        self.fraction = fraction

    def _propose(self, atoms, rng):
        super()._propose(atoms, rng)
        eligible = sorted({tag for species, tags in self._curr_tags_dict.items()
                           if self.particles is None or species in self.particles for tag in tags})
        groups = [np.flatnonzero(atoms.get_tags() == tag) for tag in eligible]
        selected = select_moving_groups(groups, self.fraction, rng, self.MAX_RANDOM_ATTEMPTS)
        if not selected:
            self._extra_info = 'MultiMove_Skipped'
            return None
        self._transaction.watch(np.concatenate(selected))
        move_groups(atoms, selected, self.max_disp, rng)
        self._extra_info = f'MultiMove_{len(selected)}_particles'
        return atoms

    def as_dict(self):
        return dict(super().as_dict(), particles=self.particles,
                    max_disp=self.max_disp, fraction=self.fraction)
