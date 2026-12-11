import copy

import pytest
from ase import Atoms

from gdpx.providers.configuration import RuntimeConfig, resolve_executor_parameters
from gdpx.providers.errors import ProviderConfigurationError
from gdpx.structures.groups import evaluate_constraint_expression


@pytest.mark.parametrize('structured', [False, True])
def test_constraints_union_and_runtime_roundtrip(structured):
    setup = {'constraints': [{'name': 'fix_atoms', 'group': 'index 0'},
                             {'name': 'fix_atoms', 'group': 'zbot 1'}]}
    params = {'setup': setup} if structured else setup
    original = copy.deepcopy(params)
    resolved = resolve_executor_parameters(params, 'min')
    atoms = Atoms('Cu3', positions=[[0, 0, 3], [0, 0, 2], [0, 0, 1]])
    assert set(evaluate_constraint_expression(atoms, resolved['constraint'])[1]) == {0, 2}
    assert 'constraints' not in resolved
    assert params == original
    runtime = RuntimeConfig.from_mapping({'potential': {'provider': 'emt'},
        'executor': {'provider': 'ase', 'method': 'min', 'parameters': params}})
    assert runtime.to_dict()['executor']['parameters'] == params


@pytest.mark.parametrize('settings', [None, {}, 'index 0', [{'name': 'fix_bonds', 'group': 'index 0'}],
    [{'name': 'fix_atoms'}], [{'name': 'fix_atoms', 'group': ''}],
    [{'name': 'fix_atoms', 'group': 'index 0', 'extra': True}]])
def test_invalid_constraints_rejected(settings):
    with pytest.raises(ProviderConfigurationError):
        resolve_executor_parameters({'setup': {'constraints': settings}}, 'min')


def test_omitted_empty_and_legacy_constraints():
    assert 'constraint' not in resolve_executor_parameters({'setup': {}}, 'min')
    expression = resolve_executor_parameters({'setup': {'constraints': []}}, 'min')['constraint']
    assert evaluate_constraint_expression(Atoms('Cu2'), expression)[1] == []
    assert resolve_executor_parameters({'constraint': 'index 0'}, 'min')['constraint'] == 'index 0'
    with pytest.raises(ProviderConfigurationError, match='not both'):
        resolve_executor_parameters({'setup': {'constraints': [], 'constraint': 'index 0'}}, 'min')


@pytest.mark.parametrize('structured', [False, True])
def test_shorthand_matches_list_and_reuses_static_selection(tmp_path, structured):
    from gdpx.execution.constraints import resolve_calculation_constraint
    short = {'constraint': 'zbot 2'}
    full = {'constraints': [{'name': 'fix_atoms', 'group': 'zbot 2'}]}
    if structured:
        short, full = {'setup': short}, {'setup': full}
    resolved = resolve_executor_parameters(short, 'min')
    assert resolved == resolve_executor_parameters(full, 'min')
    atoms = Atoms('Cu3', positions=[[0, 0, 1], [0, 0, 2], [0, 0, 3]])
    assert resolve_calculation_constraint(atoms, resolved['constraint'], tmp_path) == 'index 0 1'
    atoms.positions[:, 2] = [3, 2, 1]
    expression = resolve_executor_parameters(full, 'min')['constraint']
    assert resolve_calculation_constraint(atoms, expression, tmp_path) == 'index 0 1'
    with pytest.raises(ProviderConfigurationError, match='not both'):
        resolve_executor_parameters({'setup': {'constraint': 'zbot 2', 'constraints': []}}, 'min')


@pytest.mark.parametrize('value', ['', '  ', 2, [], {}])
def test_shorthand_requires_a_group_expression(value):
    with pytest.raises(ProviderConfigurationError, match='group expression'):
        resolve_executor_parameters({'setup': {'constraint': value}}, 'min')


def test_null_shorthand_preserves_compatibility():
    assert resolve_executor_parameters({'setup': {'constraint': None}}, 'min') == {'constraint': None}
