"""Persistent population roles and runtime mobility checks."""
import copy
from collections.abc import Mapping

import numpy as np

from gdpx.structures.groups import evaluate_group_expression, evaluate_constraint_expression
from gdpx.providers.configuration import resolve_executor_parameters

SCOPES = ('active', 'buffer')
ROLES = (*SCOPES, 'environ')
KEY = 'search_space'
FIXED_GROUPS = dict(active='not is_substrate', buffer='is_substrate and is_buffer',
                    environ='is_substrate and not is_buffer')


from gdpx.structures.roles import membership, set_roles, persist_roles, role_arrays


def set_membership(atoms, groups):
    set_roles(atoms, ~np.asarray(groups['active'], bool), groups['buffer'])


persist_membership = persist_roles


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
        if not isinstance(definition, Mapping) or set(definition) - set(ROLES):
            raise ValueError('search_space.groups accepts only active, buffer, and environ.')
        for role, expression in definition.items():
            if expression != FIXED_GROUPS[role]:
                raise ValueError(f'search_space.groups.{role} is fixed at {FIXED_GROUPS[role]!r}; '
                                 'search roles cannot be customised.')
        self.definition = copy.deepcopy(FIXED_GROUPS)
        self.constraints = []
        self.population_constraints = None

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

    def resolve(self, atoms, *, reset=False, check_runtime=True):
        groups = membership(atoms)
        if groups is None:
            set_roles(atoms, np.zeros(len(atoms), bool))
            groups = membership(atoms)
        else:
            set_membership(atoms, groups)
        if check_runtime:
            self.fixed_indices(atoms)
        return groups

    def fixed_indices(self, atoms):
        """Constraints affect motion without changing active/buffer scope."""
        from ase.constraints import FixAtoms
        selections = [set(evaluate_constraint_expression(atoms, expr)[1])
                      for expr in self.constraints]
        required = set(self.population_constraints.indices) if self.population_constraints is not None else set()
        for selected in selections:
            if any(index < 0 or index >= len(atoms) for index in selected):
                raise ValueError('Runtime constraint selects an atom index outside the candidate.')
            missing = sorted(required - selected)
            if missing:
                raise ValueError(f'Runtime constraints must be a superset of search_space.constraints; '
                                 f'missing atom indices {missing}.')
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
