"""Explicit proposal restraints, independent of chemical connectivity."""
from collections.abc import Mapping
import copy
import numpy as np
from ase.data import covalent_radii


def normalise_restraints(value=None):
    """Use geometric defaults unless an explicit empty list disables checks."""
    if value is None:
        value = [dict(name='close_atomic_contact'), dict(name='geometric')]
    if not isinstance(value, list):
        raise ValueError('restraints must be a list.')
    result = []
    for item in value:
        if isinstance(item, Mapping) and item.get('name', item.get('type')) in {'contact_count','coordination'}:
            from gdpx.structures.geometry.restraints import parse_restraints
            spec = dict(item)
            kind = spec.pop('name', spec.get('type'))
            spec['type'] = kind
            parse_restraints([spec])
            spec.pop('type')
            result.append(dict(name=kind, **spec))
            continue
        if not isinstance(item, Mapping) or item.get('name') not in {'geometric', 'close_atomic_contact'}:
            raise ValueError('Unknown proposal restraint; supported name: geometric.')
        if item.keys() - {'name', 'covalent_ratio', 'allow_isolated', 'scope'}:
            raise ValueError('geometric accepts covalent_ratio and allow_isolated.')
        scope = item.get('scope', 'inherit')
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError('Restraint scope must be a group expression or inherit.')
        if item['name'] == 'close_atomic_contact':
            if 'allow_isolated' in item:
                raise ValueError('close_atomic_contact accepts covalent_ratio and scope.')
            from gdpx.structures.geometry.fragments import positive_number
            ratio = positive_number(item.get('covalent_ratio', 0.6), 'covalent_ratio')
            result.append(dict(name='close_atomic_contact', covalent_ratio=ratio, scope=scope))
            continue
        from gdpx.structures.geometry.bond_change import _bounds
        ratio = _bounds(item.get('covalent_ratio', [0.8, 2.0]), 'covalent_ratio')
        if not 0 <= ratio[0] < ratio[1]:
            raise ValueError('geometric covalent_ratio requires 0 <= lower < upper.')
        isolated = item.get('allow_isolated', False)
        if not isinstance(isolated, bool):
            raise ValueError('allow_isolated must be a boolean.')
        result.append(dict(name='geometric', covalent_ratio=ratio, allow_isolated=isolated, scope=scope))
    return result


def validate_restraints(atoms, restraints, indices=None, use_fragments=True):
    """Check affected particles against all surrounding atoms, including environ."""
    if not restraints or not len(atoms):
        return True
    indices = list(range(len(atoms))) if indices is None else list(indices)
    tags = atoms.get_tags() if use_fragments else np.zeros(len(atoms), int)
    distances = atoms.get_all_distances(mic=True)
    radii = covalent_radii[atoms.numbers]
    for restraint in restraints:
        if restraint['name'] not in {'geometric', 'close_atomic_contact'}:
            from gdpx.structures.geometry.restraints import parse_restraints, evaluate_restraints
            spec = dict(restraint)
            spec['type'] = spec.pop('name')
            if not evaluate_restraints(atoms, parse_restraints([spec])):
                return False
            continue
        scope = restraint.get('scope', 'inherit')
        if scope == 'inherit':
            selected = indices
        else:
            from gdpx.structures.groups import evaluate_group_expression
            selected = evaluate_group_expression(atoms, scope)
        if restraint['name'] == 'close_atomic_contact':
            for i in selected:
                others = [j for j in range(len(atoms)) if j != i]
                if np.any(distances[i, others] < restraint['covalent_ratio'] * (radii[i] + radii[others])):
                    return False
            continue
        groups = {tuple(np.flatnonzero(tags == tags[i])) if use_fragments else (int(i),) for i in selected}
        lo, hi = restraint['covalent_ratio']
        for group in groups:
            others = sorted(set(range(len(atoms))) - set(group))
            if not others:
                if not restraint['allow_isolated']:
                    return False
                continue
            ds = distances[np.ix_(group, others)]
            scale = radii[list(group), None] + radii[others]
            if np.any(ds < lo * scale):
                return False
            if not restraint['allow_isolated'] and not np.any(ds <= hi * scale):
                return False
    return True


def normalise_connectivity(value=None, inherited=None):
    from gdpx.structures.geometry.fragments import FragmentPolicy
    value = {} if value is None else value
    if not isinstance(value, Mapping) or value.keys() - {'bond_scale', 'bond_overrides'}:
        raise ValueError('Operator connectivity accepts bond_scale and bond_overrides only.')
    base = inherited or {}
    from gdpx.structures.geometry.fragments import element_pair
    overrides = {}
    for source in (base.get('bond_overrides', {}), value.get('bond_overrides', {})):
        if not isinstance(source, Mapping):
            raise ValueError('bond_overrides must be a mapping.')
        for pair, distance in source.items():
            key = element_pair(pair.split('-') if isinstance(pair, str) else pair)
            overrides['-'.join(key)] = distance
    policy = FragmentPolicy(bond_ratio=value.get('bond_scale', base.get('bond_scale', 1.2)), bond_cutoffs=overrides)
    return dict(bond_scale=policy.bond_ratio, bond_overrides=policy.as_dict()['bond_cutoffs'])


def connectivity_policy(value):
    from gdpx.structures.geometry.fragments import FragmentPolicy
    return FragmentPolicy(bond_ratio=value['bond_scale'], bond_cutoffs=value['bond_overrides'])


def reject_legacy_geometry(params):
    old = {'covalent_ratio', 'allow_isolated', 'skip_distance_check'} & params.keys()
    if old:
        raise ValueError('Move geometry settings to restraints: [{name: geometric, ...}]; remove skip_distance_check. Old keys: ' + ', '.join(sorted(old)))


def bind_genetic_restraints(operator, restraints, connectivity, policy=None, group=None):
    """Validate completed offspring after restoring population membership."""
    import functools
    operator.restraints = normalise_restraints(restraints)
    operator.connectivity = normalise_connectivity(connectivity)
    operator.fragment_policy = connectivity_policy(operator.connectivity)
    operator.skip_distance_check = True
    # Historical GA collision tables must not silently filter proposals.
    if hasattr(operator, 'blmin'):
        operator.blmin = {pair: 0.0 for pair in operator.blmin}
    if hasattr(operator, 'covalent_ratio') and operator.__class__.__name__ != 'BounceMutation':
        operator.covalent_ratio = [0., 2.]
    original = operator.get_new_individual

    @functools.wraps(original)
    def generate(parents):
        child, description = original(parents)
        if child is not None:
            indices = policy.select(child, group) if policy is not None else np.flatnonzero(child.get_tags() > 0)
            if not validate_restraints(child, operator.restraints, indices,
                                       use_fragments=getattr(operator, 'use_tags', False)):
                return None, description + ' restraint failed'
        return child, description
    operator.get_new_individual = generate
    return operator
