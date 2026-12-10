"""Multiple disjoint particle exchanges, shared with basin hopping."""
from ..core import OffspringCreator
from .multi_move import particle_entries
from gdpx.structures.geometry.multi import (
    validate_fraction, normalise_swap_pairs, select_swap_groups, swap_groups,
)


class MultiSwapMutation(OffspringCreator):
    descriptor = 'MultiSwapMutation'
    min_inputs = 1
    supports_fragment_preservation = True
    fragment_mode_configurable = True

    def __init__(self, particles=None, fraction=0.33, use_tags=True, rng=None):
        super().__init__(rng=rng)
        validate_fraction(fraction)
        self.swap_pairs = normalise_swap_pairs(particles)
        self.particles, self.fraction, self.use_tags = particles, fraction, use_tags

    def mutate(self, atoms):
        pairs = select_swap_groups(particle_entries(atoms, self.use_tags), self.swap_pairs, self.fraction, self.rng)
        if not pairs:
            return None, 'NoCompatiblePair'
        child = atoms.copy()
        swap_groups(child, pairs)
        return child, f'{len(pairs)}_pairs'

    def get_new_individual(self, parents):
        child, info = self.mutate(parents[0])
        if child is None:
            return None, 'mutation: multi_swap'
        child = self.initialize_individual(parents[0], child)
        child.info['data']['parents'] = [parents[0].info['confid']]
        return self.finalize_individual(child), f'mutation: multi_swap {info}'
