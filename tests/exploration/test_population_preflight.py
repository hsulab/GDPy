import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from gdpx.exploration.population.config import PopulationConfig
from gdpx.exploration.population.random import RandomStreamRegistry


def definition(seed):
    return dict(
        search_space=dict(periodic=False, cell=[12] * 3, composition={'H2O': 1},
                          particles={'kind': 'molecule'}, restraints=[]),
        search_size=dict(initial=dict(total_size=2, builder_allocations=[
            dict(builder='random', size=1), dict(builder='seeds', size=1)]),
            generation=dict(total_size=1), retained=2),
        builders=dict(random=dict(method='random_structure_improved',
                                  region=dict(method='sphere', origin=[6, 6, 6], radius=2)),
                      seeds=dict(method='direct', frames=[seed])))


def water():
    atoms = molecule('H2O')[[1, 2, 0]]
    atoms.set_tags([10, 10, 10])
    atoms.set_cell([12] * 3)
    return atoms


def initialise(config):
    policy = PopulationConfig(config)
    streams = RandomStreamRegistry(42)
    policy.initialise_builders(config, streams)
    return policy, streams


@pytest.mark.parametrize('problem,match', [
    ('element', 'atomic numbers/counts'),
    ('count', 'atomic numbers/counts'),
    ('tags', 'particle tags'),
    ('missing_tags', 'reserved'),
    ('pbc', 'periodic boundary conditions'),
    ('cell', 'cell conflicts'),
])
def test_incompatible_seed_fails_during_initialisation(problem, match):
    seed = water()
    if problem == 'element':
        seed.numbers[0] = 6
    elif problem == 'count':
        del seed[-1]
    elif problem == 'tags':
        seed.set_tags([10, 11, 12])
    elif problem == 'missing_tags':
        del seed.arrays['tags']
    elif problem == 'pbc':
        seed.set_pbc([True, False, False])
    else:
        seed.set_cell([13] * 3)
    with pytest.raises(ValueError, match=match) as error:
        initialise(definition(seed))
    assert "builder 'seeds' seed 0" in str(error.value)


def test_templates_preserve_rng_and_seed():
    seed = water()
    seed.set_cell(None)
    original = seed.copy()
    policy, streams = initialise(definition(seed))
    pristine = RandomStreamRegistry(42)
    assert streams.get('builder/random').bit_generator.state == pristine.get('builder/random').bit_generator.state
    np.testing.assert_array_equal(seed.cell, original.cell)
    np.testing.assert_array_equal(seed.get_tags(), original.get_tags())
    trial = policy.builders['random'].run(size=1)[0]
    assert trial.get_chemical_formula() == 'H2O'
    assert len(set(trial.get_tags())) == 1
    assert trial.get_tags()[0] > 0
    assert not trial.pbc.any()
    np.testing.assert_allclose(trial.cell.lengths(), [12] * 3)


def test_checks_all_seeds_even_beyond_allocation():
    config = definition(water())
    bad = water()
    bad.set_pbc(True)
    config['builders']['seeds']['frames'].append(bad)
    with pytest.raises(ValueError, match="seed 1.*periodic boundary"):
        initialise(config)


def test_variable_composition_accepts_other_allowed_count():
    seed = water() + water()
    seed.set_tags([10, 10, 10, 11, 11, 11])
    config = definition(seed)
    config['search_space']['composition'] = {'H2O': '1:2'}
    initialise(config)


def test_atomic_particles_still_require_matching_builder_tags():
    seed = water()
    seed.set_tags([10, 11, 12])
    config = definition(seed)
    config['search_space']['particles']['kind'] = 'atom'
    with pytest.raises(ValueError, match='tag array'):
        initialise(config)


def test_supported_seed_checks_support_tags():
    support = Atoms('Cu', positions=[[0, 0, 0]], cell=[12] * 3, tags=[10])
    from gdpx.structures.roles import mark_substrate
    mark_substrate(support)
    molecule_seed = water()
    molecule_seed.set_tags(11)
    seed = support + molecule_seed
    config = definition(seed)
    config['search_space']['substrate'] = support
    initialise(config)
    config['builders']['seeds']['frames'][0].set_tags([2, 9, 9, 9])
    with pytest.raises(ValueError, match='reserved'):
        initialise(config)


@pytest.mark.parametrize('problem,match', [
    ('pbc', 'periodic boundary conditions'),
    ('cell', 'cell conflicts'),
    ('empty', 'No output templates'),
])
def test_invalid_templates_fail_before_search(monkeypatch, problem, match):
    from gdpx.structures.builders.random_structure import RandomStructureImprovedModifier
    template = water()
    if problem == 'pbc':
        template.set_pbc(True)
    elif problem == 'cell':
        template.set_cell([14] * 3)
    monkeypatch.setattr(RandomStructureImprovedModifier, 'build_templates',
                        lambda self: [] if problem == 'empty' else [template])
    with pytest.raises(ValueError, match=match) as error:
        initialise(definition(water()))
    assert "builder 'random' templates" in str(error.value)


def test_periodic_seed_missing_cell_is_filled():
    seed = water()
    seed.set_pbc(True)
    seed.set_cell(None)
    config = definition(seed)
    config['search_space']['periodic'] = True
    policy, _ = initialise(config)
    loaded = policy.builders['seeds'].run()[0]
    np.testing.assert_allclose(loaded.cell.lengths(), [12] * 3)
    assert loaded.pbc.all()


def test_seed_variable_cell_bounds():
    config = definition(water())
    del config['builders']['random']
    config['search_size']['initial']['builder_allocations'] = [dict(builder='seeds', size=2)]
    config['search_space']['cell'] = {'volume': 1728, 'bounds': {'a': [10, 13]}}
    initialise(config)
    config['builders']['seeds']['frames'][0].set_cell([14, 12, 12])
    with pytest.raises(ValueError, match='outside search_space.cell.bounds'):
        initialise(config)


def test_fixed_cells_agree_without_search_cell():
    config = definition(water())
    del config['search_space']['cell']
    config['builders']['random']['box'] = [13] * 3
    with pytest.raises(ValueError, match='fixed-cell seeds and builders must agree'):
        initialise(config)


def test_direct_fixed_cells_agree_without_search_cell():
    config = definition(water())
    del config['search_space']['cell']
    del config['builders']['random']
    config['search_size']['initial']['builder_allocations'] = [dict(builder='seeds', size=2)]
    second = water()
    second.set_cell([13] * 3)
    config['builders']['seeds']['frames'].append(second)
    with pytest.raises(ValueError, match='fixed-cell seeds and builders must agree'):
        initialise(config)


@pytest.mark.parametrize('change,match', [('order', 'atomic-number order'), ('labels', 'tag array')])
def test_same_composition_with_different_layout_is_rejected(change, match):
    seed = water()
    if change == 'order':
        seed = seed[[2, 0, 1]]
    else:
        seed.set_tags([19, 19, 19])
    with pytest.raises(ValueError, match=match):
        initialise(definition(seed))


def test_unsorted_builder_layout_is_respected():
    seed = molecule('H2O')
    seed.set_tags([10, 10, 10])
    config = definition(seed)
    config['builders']['random']['sort_by_tags'] = False
    initialise(config)
    config['builders']['seeds']['frames'] = [water()]
    with pytest.raises(ValueError, match='atomic-number order'):
        initialise(config)


def test_conflicting_random_builder_layouts_are_rejected():
    config = definition(water())
    config['builders']['unsorted'] = dict(config['builders']['random'], sort_by_tags=False)
    with pytest.raises(ValueError, match='atomic-number order'):
        initialise(config)


def test_preflight_never_runs_random_placement(monkeypatch):
    from gdpx.structures.builders.random_structure import RandomStructureImprovedModifier
    def unexpected_run(*args, **kwargs):
        pytest.fail('Preflight must not run random placement')
    monkeypatch.setattr(RandomStructureImprovedModifier, 'run', unexpected_run)
    initialise(definition(water()))


def test_seed_positions_do_not_affect_template_matching():
    seed = water()
    seed.positions[:] = 0
    initialise(definition(seed))
    seed.positions[:] = [[100, 0, 0], [0, -50, 0], [0, 0, 200]]
    initialise(definition(seed))
