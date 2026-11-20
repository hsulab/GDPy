"""Population atom roles, independent of fragment tags and calculation providers."""
import copy
from collections.abc import Mapping

import numpy as np

from gdpx.structures.groups import evaluate_group_expression, evaluate_constraint_expression
from gdpx.providers.configuration import resolve_executor_parameters

SCOPES = ('active', 'buffer')
ROLES = (*SCOPES, 'environ')
KEY = 'search_space'


def membership(atoms):
    """Read persisted membership; ASE databases store custom arrays in data."""
    saved = atoms.info.get('data', {}).get(KEY)
    result = {}
    for role in SCOPES:
        array = atoms.arrays.get('gdpx_' + role)
        if array is None and saved is not None:
            array = saved[role]
        if array is None:
            return None
        if len(array) != len(atoms):
            raise ValueError('Search-space membership does not match atom count.')
        result[role] = np.asarray(array, dtype=bool)
    result['environ'] = ~(result['active'] | result['buffer'])
    return result


def set_membership(atoms, groups):
    groups = dict(groups, environ=~(np.asarray(groups['active'], dtype=bool) |
                                      np.asarray(groups['buffer'], dtype=bool)))
    for role in ROLES:
        atoms.set_array('gdpx_' + role, np.asarray(groups[role], dtype=bool))
    atoms.arrays.pop("gdpx_frozen", None)
    persist_membership(atoms)


def persist_membership(atoms):
    groups = membership(atoms)
    if groups is not None:
        data = dict(atoms.info.get('data', {}))
        data[KEY] = {k: v.tolist() for k, v in groups.items()}
        atoms.info['data'] = data


def transfer_membership(source, target):
    groups = membership(source)
    if groups is not None:
        if len(source) != len(target) or not np.array_equal(source.numbers, target.numbers):
            raise ValueError('Calculation changed atom identity while transferring search-space membership.')
        set_membership(target, groups)


class SearchSpace:
    def __init__(self, definition=None):
        if definition is None:
            definition = {}
        if isinstance(definition, Mapping) and 'frozen' in definition:
            raise ValueError('system.search_space.frozen was removed; set constraint in the runtime.')
        if not isinstance(definition, Mapping) or set(definition) - set(SCOPES):
            raise ValueError('system.search_space accepts active and buffer group expressions.')
        self.definition = copy.deepcopy(dict(definition))
        for role, expression in self.definition.items():
            if expression is not None and (not isinstance(expression, str) or not expression.strip()):
                raise ValueError(f'system.search_space.{role} must be a group expression or null.')
        self.constraints = []

    def prepare_runtime(self, definition):
        """Keep calculation constraints owned by the runtime."""
        return copy.deepcopy(definition)

    def bind_runtime(self, definition, simulation=None):
        executors = [definition['executor']]
        if simulation is not None:
            from ..simulated_annealing.protocol import simulation_executor
            executors.append(simulation_executor(simulation))
        self.constraints = [resolve_executor_parameters(e.get('parameters', {}), e['method']).get('constraint')
                            for e in executors]

    def resolve(self, atoms, *, reset=False):
        groups = None if reset else membership(atoms)
        if groups is None:
            groups = {}
            for role in SCOPES:
                expr = self.definition.get(role)
                if role == 'active' and expr is None:
                    groups[role] = atoms.get_tags() != 0 if atoms.has('tags') else np.ones(len(atoms), bool)
                elif role == 'buffer' and expr is None:
                    groups[role] = np.zeros(len(atoms), bool)
                else:
                    mask = np.zeros(len(atoms), bool)
                    if expr is not None:
                        mask[evaluate_group_expression(atoms, expr)] = True
                    groups[role] = mask
        if np.any(groups['active'] & groups['buffer']):
            raise ValueError('search_space.active and buffer must not overlap.')
        groups['environ'] = ~(groups['active'] | groups['buffer'])
        set_membership(atoms, groups)
        self.fixed_indices(atoms)
        return groups

    def fixed_indices(self, atoms):
        """Constraints affect motion without changing active/buffer scope."""
        from ase.constraints import FixAtoms
        selections = [set(evaluate_constraint_expression(atoms, expr)[1])
                      for expr in self.constraints]
        if selections and any(value != selections[0] for value in selections[1:]):
            raise ValueError('Inconsistent runtime constraints: SA simulation and minimisation '
                             'must freeze the same atoms.')
        fixed = selections[0] if selections else set()
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                fixed.update(constraint.get_indices())
        return sorted(fixed)

    def select(self, atoms, expression=None, movable=False):
        groups = self.resolve(atoms)
        if expression is None:
            selected = groups['active'].copy()
        else:
            selected = np.zeros(len(atoms), bool)
            selected[evaluate_group_expression(atoms, expression)] = True
        if movable:
            selected &= groups['active'] | groups['buffer']
            selected[self.fixed_indices(atoms)] = False
        return np.flatnonzero(selected).tolist()
