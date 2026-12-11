import copy

import numpy as np
import pytest
from ase import Atoms

from gdpx.exploration.population.config import PopulationConfig
from gdpx.exploration.population.random import RandomStreamRegistry


def minimal():
    return dict(search_space=dict(periodic=False, composition={'Cu': 1}, cell=[10] * 3),
                search_size=dict(initial={'total_size': 2}, generation={'total_size': 1}))


def initialise(definition):
    policy = PopulationConfig(definition)
    policy.initialise_builders(definition, RandomStreamRegistry(42))
    return policy


def test_default_builder_generates_and_roundtrips():
    config = minimal()
    config['search_space']['composition'] = {'Cu': 2}
    original = copy.deepcopy(config)
    policy = initialise(config)
    assert config == original
    assert policy.initial_builder_allocations[0]['builder'] == 'random'
    frames = policy._prepare_initial_population(policy.builders)
    assert len(frames) == 2
    for atoms in frames:
        assert atoms.numbers.tolist() == [29, 29]
        assert atoms.get_tags().tolist() == [1, 2]
        assert not atoms.pbc.any()
        np.testing.assert_allclose(atoms.cell.lengths(), [10] * 3)
        assert ((atoms.positions >= 0) & (atoms.positions < 10)).all()
    restored = initialise(policy.serialise(config))
    assert restored.initial_builder_allocations == policy.initial_builder_allocations


def test_default_substrate_supplies_cell_and_region():
    config = minimal()
    del config['search_space']['cell']
    support = Atoms('Pt', positions=[[1, 2, 3]], cell=[10] * 3, tags=[0])
    config['search_space']['substrate'] = support
    policy = initialise(config)
    atoms = policy._prepare_initial_population(policy.builders)[0]
    assert atoms.numbers.tolist() == [78, 29]
    assert atoms.get_tags().tolist() == [0, 1]
    np.testing.assert_allclose(atoms.positions[0], support.positions[0])
    np.testing.assert_allclose(atoms.cell, support.cell)


def test_single_explicit_builder_gets_full_allocation():
    config = minimal()
    config['builders'] = {'seed': dict(method='direct', frames=[Atoms('Cu', tags=[1])])}
    policy = initialise(config)
    assert policy.initial_builder_allocations[0]['builder'] == 'seed'
    assert policy.initial_builder_allocations[0]['size'] == 2


def test_multiple_builders_require_explicit_allocations():
    config = minimal()
    config['builders'] = {name: {'method': 'random_structure_improved'} for name in ['a', 'b']}
    with pytest.raises(ValueError, match='Multiple population builders require'):
        PopulationConfig(config)
    config['search_size']['initial']['builder_allocations'] = [dict(builder='b', size=2)]
    assert initialise(config).initial_builder_allocations[0]['builder'] == 'b'


@pytest.mark.parametrize('missing', ['composition', 'cell'])
def test_default_builder_requires_construction_inputs(missing):
    config = minimal()
    del config['search_space'][missing]
    with pytest.raises(ValueError, match='Omitting population.builders requires'):
        PopulationConfig(config)


def test_variable_cell_selects_bulk_builder():
    config = minimal()
    config['search_space'].update(periodic=True, composition={'Cu': 4}, cell={'volume': 48})
    policy = initialise(config)
    assert policy.builders['random'].name == 'random_bulk'


def test_explicit_empty_builders_are_not_replaced():
    config = minimal()
    config['builders'] = {}
    with pytest.raises(ValueError, match='non-empty mapping'):
        PopulationConfig(config)


@pytest.mark.parametrize('completion', [None, {}, {'method': 'builder'}])
def test_ga_completion_defaults_to_implicit_random_builder(completion):
    from gdpx.exploration.factory import create_exploration
    strategy = dict(method='genetic_algorithm', convergence={'generation': 1})
    if completion is not None:
        strategy['completion'] = completion
    recipe = dict(method='global_optimisation', population=minimal(), strategy=strategy)
    engine = create_exploration(recipe)[0]
    allocations = engine.generation_manager.allocate_completion_sizes(3)
    assert allocations[0]['builder'] == 'random'
    assert allocations[0]['size'] == 3
    assert engine.generation_manager.completion_builder_proportions[0]['proportion'] == 1.0
    assert recipe['strategy'] == strategy


def test_ga_completion_defaults_to_named_builder():
    from gdpx.exploration.factory import create_exploration
    config = minimal()
    config['builders'] = {'custom': {'method': 'random_structure_improved'}}
    engine = create_exploration(dict(method='global_optimisation', population=config,
        strategy=dict(method='genetic_algorithm', convergence={'generation': 1})))[0]
    assert engine.generation_manager.allocate_completion_sizes(1)[0]['builder'] == 'custom'


def test_ga_multiple_builders_require_completion_selection():
    from gdpx.exploration.factory import create_exploration
    config = minimal()
    config['builders'] = {name: {'method': 'random_structure_improved'} for name in ['a', 'b']}
    config['search_size']['initial']['builder_allocations'] = [dict(builder='a', size=2)]
    recipe = dict(method='global_optimisation', population=config,
                  strategy=dict(method='genetic_algorithm', convergence={'generation': 1}))
    with pytest.raises(ValueError, match='Multiple population builders require strategy.completion.builders'):
        create_exploration(recipe)
    recipe['strategy']['completion'] = {'builders': [{'name': 'b'}]}
    engine = create_exploration(recipe)[0]
    assert engine.generation_manager.allocate_completion_sizes(1)[0]['builder'] == 'b'


def test_ga_explicit_empty_completion_is_rejected():
    from gdpx.exploration.factory import create_exploration
    recipe = dict(method='global_optimisation', population=minimal(),
                  strategy=dict(method='genetic_algorithm', convergence={'generation': 1},
                                completion={'builders': []}))
    with pytest.raises(ValueError, match='nonempty list'):
        create_exploration(recipe)
