"""Place a selected atomic particle near a scoped attach site."""
from collections.abc import Mapping

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from gdpx.structures.geometry.bond_change import _bounds, reject_obsolete_arguments
from gdpx.structures.groups import evaluate_group_expression
from gdpx.sampling.moves._bond import BondOperator


class BondFormOperator(BondOperator):
    name = "bond_form"
    geometry_version = 7

    def __init__(self, particles=None, cutoffs=(0.0, 3.5),
                 attach=None, **kwargs):
        reject_obsolete_arguments(kwargs)
        if {'bond', 'acceptor', 'acceptor_group'} & kwargs.keys():
            raise TypeError('bond_form uses attach.group instead of bond, acceptor and acceptor_group.')
        if (not isinstance(particles, (list, tuple)) or not particles
                or any(not isinstance(p, str) or p not in atomic_numbers for p in particles)):
            raise ValueError('particles must list atomic particle symbols.')
        window = _bounds(cutoffs, 'cutoffs')
        if not 0 <= window[0] < window[1]:
            raise ValueError('Invalid cutoffs bounds.')
        destination = {} if attach is None else attach
        if not isinstance(destination, Mapping) or destination.keys() - {'method', 'group', 'radius_scale'}:
            raise ValueError('attach accepts method, group and radius_scale.')
        destination = dict(destination)
        if destination.setdefault('method', 'sites') != 'sites':
            raise ValueError('bond_form attach.method must be sites.')
        if 'group' in destination and (not isinstance(destination['group'], str) or not destination['group'].strip()):
            raise ValueError('attach.group must be a nonempty group expression.')
        radius = _bounds(destination.get('radius_scale', [1., 1.]), 'radius_scale')
        if not 0 < radius[0] <= radius[1]:
            raise ValueError('radius_scale must satisfy 0 < inner <= outer.')
        destination['radius_scale'] = radius
        super().__init__(dict(particles=sorted(set(particles)), cutoffs=window,
            attach=destination), **kwargs)

    def _propose(self, atoms, rng):
        self._extra_info = 'BondForm_Skipped'
        # Select existing search particles before inspecting geometry. A bond
        # to an atom outside the particle does not change its eligibility.
        self._check_region(atoms)
        tags = atoms.get_tags()
        moving = [int(i) for species, values in self._curr_tags_dict.items()
                  if species in self.particles for tag in values if tag > 0
                  for i in np.flatnonzero(tags == tag)]
        policy = getattr(self, 'search_space', None)
        if policy is not None:
            roles = policy.resolve(atoms)
            scope = set(policy.select(atoms, self.group)) & set(np.flatnonzero(roles['active'] | roles['buffer']))
            fixed = set(policy.fixed_indices(atoms))
        else:
            scope = set(evaluate_group_expression(atoms, self.group)) if self.group else set(np.flatnonzero(tags > 0))
            fixed = set()
            for constraint in atoms.constraints:
                if not hasattr(constraint, 'get_indices'):
                    raise ValueError('Bond moves require constraints exposing fixed indices.')
                fixed.update(constraint.get_indices())
        moving = sorted(set(moving) & scope - fixed)
        dest = self.settings['attach']
        sites = scope
        if 'group' in dest:
            selected = evaluate_group_expression(atoms, dest['group'])
            if any(i < 0 or i >= len(atoms) for i in selected):
                raise ValueError('attach.group contains out-of-range indices.')
            sites = scope & set(selected)
        radii = covalent_radii[atoms.numbers]
        distances = atoms.get_all_distances(mic=True)
        low, high = self.settings['cutoffs']
        choices = [(j, i) for i in moving for j in sorted(sites)
                   if i != j and tags[i] != tags[j] and low <= distances[i, j] <= high
                   and distances[i, j] > self.fragment_policy.cutoff((atoms[i].symbol, atoms[j].symbol))]
        if not choices:
            return None
        for _ in range(self.MAX_RANDOM_ATTEMPTS):
            stationary, moving = choices[int(rng.integers(len(choices)))]
            direction = rng.normal(size=3)
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            lo, hi = np.asarray(dest['radius_scale']) * (radii[stationary] + radii[moving])
            target_distance = rng.uniform(lo**3, hi**3)**(1/3)
            original = atoms.positions[moving].copy()
            self._transaction.watch([moving])
            atoms.positions[moving] = atoms.positions[stationary] + direction / norm * target_distance
            actual = atoms.get_distances(moving, range(len(atoms)), mic=True)
            cutoff = self.fragment_policy.cutoff((atoms[stationary].symbol, atoms[moving].symbol))
            valid = actual[stationary] <= cutoff and np.isclose(actual[stationary], target_distance)
            if valid:
                event = dict(operation='form', pair=[int(stationary), int(moving)],
                    moved_indices=[int(moving)], tag_indices=[], tags_before=[], tags_after=[],
                    bond_distance=float(actual[stationary]), attach_site=int(stationary))
                # Persistent tags are reconciled after relaxation by the search
                # engine; proposal selection must not merge a substrate-bound H.
                self._transaction.set_info('bond_change', event)
                self._state['bond_change'] = event
                self._extra_info = f'BondForm_{stationary}_{moving}'
                return atoms
            atoms.positions[moving] = original
        self._extra_info = 'BondForm_Failed'
        return None
