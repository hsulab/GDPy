"""Fragment splitting proposals with scoped destination selection."""
from collections.abc import Mapping

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.formula import Formula

from gdpx.structures.geometry.fragments import component, element_pair
from gdpx.structures.groups import evaluate_group_expression
from gdpx.structures.geometry.bond_change import reject_obsolete_arguments
from gdpx.sampling.moves._bond import BondOperator



def formula(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Particle formulas must be nonempty strings.')
    counts = Formula(value).count()
    if not counts or any(s not in atomic_numbers or n < 1 for s, n in counts.items()):
        raise ValueError('Invalid particle formula: ' + value)
    return counts


def _settings(particles, detach, attach, cutoffs, covalent_ratio):
    if not isinstance(particles, (list, tuple)) or not particles:
        raise ValueError('particles must list parent molecular formulas.')
    if not isinstance(detach, Mapping) or 'fragment' not in detach:
        raise ValueError('detach.fragment is required.')
    if detach.keys() - {'fragment', 'bond'}:
        raise ValueError('detach accepts fragment and optional bond.')
    wanted = formula(detach['fragment'])
    for parent in particles:
        counts = formula(parent)
        if any(n > counts.get(symbol, 0) for symbol, n in wanted.items()) or counts == wanted:
            raise ValueError('detach.fragment must be a proper part of each parent particle.')
    bond = detach.get('bond')
    pair = None if bond is None else list(element_pair(bond.split('-') if isinstance(bond, str) else bond))
    from gdpx.structures.geometry.bond_change import _bounds
    window, ratios = _bounds(cutoffs, 'cutoffs'), _bounds(covalent_ratio, 'covalent_ratio')
    if not 0 <= window[0] < window[1] or not 0 < ratios[0] < 1 < ratios[1]:
        raise ValueError('Invalid cutoffs or covalent_ratio bounds.')
    destination = {} if attach is None else attach
    if not isinstance(destination, Mapping) or destination.keys() - {'method', 'group', 'radius_scale'}:
        raise ValueError('attach accepts method, group and radius_scale.')
    destination = dict(destination)
    method = destination.setdefault('method', 'shell')
    if method not in {'shell', 'sites'}:
        raise ValueError('attach.method must be shell or sites.')
    if 'group' in destination and (method != 'sites' or not isinstance(destination['group'], str) or not destination['group'].strip()):
        raise ValueError('attach.group requires sites and a nonempty group expression.')
    radii = _bounds(destination.get('radius_scale', [1.5, 2.] if method == 'shell' else [1., 1.2]), 'radius_scale')
    if not 0 < radii[0] <= radii[1]:
        raise ValueError('radius_scale must satisfy 0 < inner <= outer.')
    destination['radius_scale'] = radii
    return dict(particles=list(particles), detach=dict(fragment=detach["fragment"], bond=pair),
                attach=destination, cutoffs=window, covalent_ratio=ratios)


def _propose_fragment(operator, atoms, rng):
    """Borrow atoms through the operator transaction; invalid trials roll back."""
    policy = getattr(operator, 'search_space', None)
    if policy is not None:
        roles = policy.resolve(atoms)
        scope = set(policy.select(atoms, operator.group)) & set(np.flatnonzero(roles['active'] | roles['buffer']))
        fixed = set(policy.fixed_indices(atoms))
    else:
        scope = set(evaluate_group_expression(atoms, operator.group)) if operator.group else set(np.flatnonzero(atoms.get_tags() > 0))
        fixed = set()
        for constraint in atoms.constraints:
            if not hasattr(constraint, 'get_indices'):
                raise ValueError('Bond moves require constraints exposing fixed indices.')
            fixed.update(constraint.get_indices())
    if operator.region.__class__.__name__ == 'AutoRegion':
        operator.region._atoms = atoms
    region = operator.region.get_contained_tags_dict(atoms, operator.region.get_tags_dict(atoms))
    eligible = {t for values in region.values() for t in values}
    config = operator.settings
    tags = atoms.get_tags()
    mask = np.zeros(len(atoms), bool)
    mask[list(scope)] = True
    graph, edges = operator.fragment_policy.graph(atoms, active=mask)
    wanted = formula(config['detach']['fragment'])
    parents = [formula(p) for p in config['particles']]
    choices = []
    for tag in sorted(eligible - {0}):
        parent = set(np.flatnonzero(tags == tag))
        if not parent <= scope or formula(atoms[sorted(parent)].get_chemical_formula()) not in parents:
            continue
        local = [neighbors & parent for neighbors in graph]
        if component(local, min(parent)) != parent:
            continue
        for i, j in edges:
            if i not in parent or j not in parent:
                continue
            if config['detach']['bond'] is not None and list(element_pair((atoms[i].symbol, atoms[j].symbol))) != config['detach']['bond']:
                continue
            if not config['cutoffs'][0] <= atoms.get_distance(i, j, mic=True) <= config['cutoffs'][1]:
                continue
            for stationary, moving in ((i, j), (j, i)):
                part = component(local, moving, frozenset((i, j)))
                rest = parent - part
                if stationary in part or not rest or part & fixed:
                    continue
                if formula(atoms[sorted(part)].get_chemical_formula()) == wanted:
                    choices.append((stationary, moving, sorted(rest), sorted(part), parent))
    dest = config['attach']
    sites = scope
    if dest['method'] == 'sites' and 'group' in dest:
        selected = evaluate_group_expression(atoms, dest['group'])
        if any(i < 0 or i >= len(atoms) for i in selected):
            raise ValueError('attach.group contains out-of-range indices.')
        sites = scope & set(selected)
    if not choices:
        return None
    radii = covalent_radii[atoms.numbers]
    for _ in range(operator.MAX_RANDOM_ATTEMPTS):
        stationary, moving, rest, part, parent = choices[int(rng.integers(len(choices)))]
        center = stationary
        if dest['method'] == 'sites':
            candidates = sorted(sites - parent)
            if not candidates:
                continue
            center = int(rng.choice(candidates))
        direction = rng.normal(size=3)
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        lo, hi = np.asarray(dest['radius_scale']) * (radii[center] + radii[moving])
        distance = rng.uniform(lo**3, hi**3)**(1/3)
        target = atoms.positions[center] + direction / norm * distance
        original = atoms.positions[part].copy()
        operator._transaction.watch(part)
        atoms.positions[part] += target - atoms.positions[moving]
        others = sorted(set(range(len(atoms))) - set(part))
        distances = atoms.get_all_distances(mic=True)
        separated = np.all(distances[np.ix_(part, rest)] > operator.covalent_max * (radii[part,None] + radii[rest]))
        collision_free = operator.skip_distance_check or np.all(distances[np.ix_(part, others)] >= operator.covalent_min * (radii[part,None] + radii[others]))
        if separated and collision_free and np.isclose(distances[center,moving], distance):
            operator._transaction.watch(part, names=('tags',))
            new_tag = int(tags.max()) + 1
            atoms.arrays['tags'][part] = new_tag
            event = dict(operation='break', pair=[int(stationary), int(moving)], moved_indices=part,
                tag_indices=part, tags_before=tags[part].tolist(), tags_after=[new_tag]*len(part),
                bond_distance=float(distances[stationary,moving]), attach_site=int(center),
                products=[atoms[rest].get_chemical_formula(), atoms[part].get_chemical_formula()])
            operator._transaction.set_info('bond_change', event)
            operator._state['bond_change'] = event
            operator._extra_info = f'BondBreak_{stationary}_{moving}'
            return atoms
        atoms.positions[part] = original
    return None


class BondBreakOperator(BondOperator):
    """Split a parent particle and translate its detached fragment."""

    name = "bond_break"
    geometry_version = 6

    def __init__(self, particles=None, detach=None, cutoffs=(0.0, 3.5),
                 covalent_ratio=(0.8, 1.2), attach=None, **kwargs):
        reject_obsolete_arguments(kwargs)
        if {'products', 'bond', 'acceptor'} & kwargs.keys():
            raise TypeError('bond_break uses detach.fragment, detach.bond and attach instead of products, bond and acceptor.')
        settings = _settings(particles, detach, attach, cutoffs, covalent_ratio)
        super().__init__(settings, **kwargs)

    def _propose(self, atoms, rng):
        self._extra_info = 'BondBreak_Skipped'
        return _propose_fragment(self, atoms, rng)
