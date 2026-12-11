import copy
import json

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from gdpx.exploration.population.constraints import PopulationConstraints
from gdpx.exploration.population.search_space import SearchSpace


def substrate():
    atoms = Atoms('Cu2', positions=[[2, 2, 2], [2, 2, 4.5]], cell=[10]*3, pbc=True, tags=[10, 11])
    from gdpx.structures.roles import mark_substrate
    mark_substrate(atoms)
    return atoms


def candidate():
    return substrate() + Atoms('Cu', positions=[[4.5, 2, 4.5]], tags=[12])


def fixed(group='zbot 1'):
    return PopulationConstraints([dict(name='fix_atoms', group=group)], substrate())


def runtime(expression=None):
    return {'executor': {'provider': 'ase', 'method': 'min', 'parameters': {
        'setup': {} if expression is None else {'constraints': [{'name': 'fix_atoms', 'group': expression}]}, 'stop': {'steps': 2, 'fmax': .1}}}}


@pytest.mark.parametrize('settings', [dict(name='fix_atoms', group='index 0'),
    [{'name': 'fix_bond', 'group': 'index 0'}], [{'name': 'fix_atoms', 'group': 'index 2'}],
    [{'name': 'fix_atoms', 'group': 'index -1'}], [{'name': 'fix_atoms', 'group': 'symbol O'}]])
def test_only_substrate_fix_atoms_is_supported(settings):
    with pytest.raises(ValueError):
        PopulationConstraints(settings, substrate())
    with pytest.raises(ValueError, match='requires search_space.substrate'):
        PopulationConstraints([dict(name='fix_atoms', group='index 0')], None)


def test_selection_is_static_and_unfrozen_substrate_may_relax():
    policy = fixed()
    atoms = candidate()
    atoms.positions[1, 2] = 1  # Becomes the bottom atom; it must not become frozen.
    policy.apply(atoms)
    assert policy.indices == [0]
    assert atoms.constraints[-1].get_indices().tolist() == [0]
    atoms.positions[0, 2] += .001
    with pytest.raises(ValueError, match='frozen substrate atoms.*0.*moved'):
        policy.apply(atoms)


def test_periodic_images_tolerance_and_identity():
    policy = fixed()
    atoms = candidate()
    atoms.positions[0] += [10, 0, 0]
    policy.apply(atoms)
    atoms.positions[0, 2] += 1e-7
    policy.apply(atoms)
    atoms.numbers[0] = 8
    with pytest.raises(ValueError, match='identity'):
        policy.apply(atoms)


def test_runtime_precedence_superset_and_sa_consistency():
    constraints = fixed()
    policy = SearchSpace()
    policy.population_constraints = constraints
    injected = constraints.prepare_runtime(runtime())
    assert injected['executor']['parameters']['setup']['constraints'] == [{'name': 'fix_atoms', 'group': 'index 0'}]
    explicit = runtime('index 0 2')
    assert constraints.prepare_runtime(explicit) == explicit
    policy.bind_runtime(explicit)
    assert policy.fixed_indices(candidate()) == [0, 2]
    policy.bind_runtime(runtime('index 1'))
    with pytest.raises(ValueError, match='superset.*missing atom indices.*0'):
        policy.fixed_indices(candidate())
    policy.bind_runtime(runtime('index 0 3'))
    with pytest.raises(ValueError, match='outside'):
        policy.fixed_indices(candidate())
    policy.constraints = ['index 0', 'index 0 2']
    with pytest.raises(ValueError, match='Inconsistent runtime constraints'):
        policy.fixed_indices(candidate())


def test_persisted_reference_rejects_changed_or_removed_constraints(tmp_path):
    policy = fixed()
    policy.bind_directory(tmp_path)
    fixed().bind_directory(tmp_path)
    saved = json.loads((tmp_path/'population_constraints.json').read_text())
    assert saved['indices'] == [0]
    moved = substrate()
    moved.positions[0, 2] += .1
    with pytest.raises(ValueError, match='changed on restart'):
        PopulationConstraints(policy.settings, moved).bind_directory(tmp_path)
    with pytest.raises(ValueError, match='changed on restart'):
        PopulationConstraints([], substrate()).bind_directory(tmp_path)


@pytest.mark.parametrize('method', ['genetic_algorithm', 'basin_hopping', 'simulated_annealing'])
def test_search_keeps_substrate_fixed_and_restarts(tmp_path, method):
    from gdpx.exploration.factory import create_exploration
    from gdpx.exploration.persist.database import GlobalOptimisationDatabase
    path = tmp_path/'substrate.xyz'
    write(path, substrate())
    seed = tmp_path/'seed.xyz'
    write(seed, candidate())
    population = dict(search_space=dict(substrate=str(path), composition={'Cu': 1}, restraints=[],
        constraints=[{'name': 'fix_atoms', 'group': 'zbot 1'}]),
        search_size=dict(initial={'total_size': 1}, generation={'total_size': 1}),
        builders={'seed': {'method': 'direct', 'frames': str(seed)}})
    strategy = dict(method=method, convergence={'generation': 1})
    if method == 'basin_hopping':
        strategy.update(steps_per_chain=1, operators=[{'method': 'multi_move', 'max_disp': .01}])
    elif method == 'genetic_algorithm':
        strategy.update(mutation={'size': 1}, operators={'mutation': {'method': 'multi_move', 'max_disp': .01}})
    else:
        strategy.update(temperatures=[[600, 300]], simulation=dict(provider='ase', method='md', parameters=dict(
            setup={'ensemble': {'method': 'nvt'}, 'timestep': .1, 'velocities': {'remove_rotation': False},
                   'regulator': {'name': 'berendsen', 'parameters': {'Tdamp': 10}}}, stop={'steps': 2})))
    recipe = dict(method='global_optimisation', random_seed=42, population=population, strategy=strategy)
    def build():
        obj = create_exploration(copy.deepcopy(recipe))
        obj = obj[0] if isinstance(obj, list) else obj
        obj.directory = tmp_path/'run'
        rt = runtime()
        rt['potential'] = {'provider': 'emt'}
        obj.register_runtime(rt)
        obj.materialize_worker()
        return obj
    engine = build()
    engine.run()
    build().run()
    db = GlobalOptimisationDatabase(tmp_path/'run'/'candidates.db')
    frames = db.get_all_relaxed_candidates()
    assert len(frames) >= 2
    for atoms in frames:
        np.testing.assert_allclose(atoms.positions[0], substrate().positions[0], atol=1e-6)
    assert (tmp_path/'run'/'population_constraints.json').exists()


@pytest.mark.parametrize('method', ['genetic_algorithm', 'basin_hopping', 'simulated_annealing'])
def test_moved_result_is_rejected_before_scoring(tmp_path, monkeypatch, method):
    from gdpx.exploration.factory import create_exploration
    from gdpx.execution.workers.drive import DriverBasedWorker
    from ase.db import connect
    support_path, seed_path = tmp_path/'support.xyz', tmp_path/'seed.xyz'
    write(support_path, substrate())
    write(seed_path, candidate())
    config = dict(method='global_optimisation', random_seed=42,
        population=dict(search_space=dict(substrate=str(support_path), composition={'Cu': 1}, restraints=[],
            constraints=[{'name': 'fix_atoms', 'group': 'zbot 1'}]),
            search_size=dict(initial={'total_size': 1}, generation={'total_size': 1}),
            builders={'seed': {'method': 'direct', 'frames': str(seed_path)}}),
        strategy=dict(method=method, convergence={'generation': 0}))
    if method == 'basin_hopping':
        config['strategy'].update(steps_per_chain=1, operators=[{'method': 'multi_move'}])
    elif method == 'simulated_annealing':
        config['strategy'].update(temperatures=[], simulation=dict(provider='ase', method='md',
            parameters=dict(setup={'ensemble': {'method': 'nvt'}, 'timestep': .1,
                'regulator': {'name': 'berendsen', 'parameters': {'Tdamp': 10}}}, stop={'steps': 2})))
    obj = create_exploration(config)
    obj = obj[0] if isinstance(obj, list) else obj
    obj.directory = tmp_path/'run'
    rt = runtime()
    rt['potential'] = {'provider': 'emt'}
    obj.register_runtime(rt)
    obj.materialize_worker()
    retrieve = DriverBasedWorker.retrieve
    def corrupted(self, *args, **kwargs):
        results = retrieve(self, *args, **kwargs)
        for trajectory in results:
            trajectory[-1].positions[0, 2] += .01
        return results
    monkeypatch.setattr(DriverBasedWorker, 'retrieve', corrupted)
    with pytest.raises(ValueError, match='frozen substrate atoms.*moved'):
        obj.run()
    assert connect(tmp_path/'run'/'candidates.db').count(relaxed=1) == 0


def test_no_silent_reference_reset_for_existing_search(tmp_path):
    from ase.db import connect
    connect(tmp_path/'candidates.db').write(candidate())
    with pytest.raises(ValueError, match='Cannot add population constraints'):
        fixed().bind_directory(tmp_path)


def test_saved_candidates_are_verified_on_restart(tmp_path):
    from ase.db import connect
    policy = fixed()
    policy.bind_directory(tmp_path)
    atoms = candidate()
    atoms.positions[0, 2] += .1
    from gdpx.structures.roles import persist_roles
    persist_roles(atoms)
    connect(tmp_path/'candidates.db').write(atoms, data=atoms.info['data'])
    with pytest.raises(ValueError, match='Restored candidate.*moved'):
        policy.bind_directory(tmp_path)


def test_group_can_select_all_environ_atoms():
    assert fixed('environ').indices == [0, 1]


def test_constraints_location_and_roundtrip(tmp_path):
    from gdpx.exploration.population.config import PopulationConfig
    support = tmp_path / 'substrate.xyz'
    write(support, substrate())
    settings = [dict(name='fix_atoms', group='zbot 1')]
    config = dict(search_space=dict(substrate=str(support), composition={'Cu': 1}, constraints=settings),
                  search_size=dict(initial={'total_size': 1}, generation={'total_size': 1}))
    population = PopulationConfig(config)
    assert population.constraints.indices == [0]
    from gdpx.exploration.factory import create_exploration
    engine = create_exploration(dict(method='global_optimisation', population=config,
        strategy=dict(method='basin_hopping', convergence={'generation': 0},
                      steps_per_chain=1, operators=[{'method': 'multi_move'}])))
    restored = engine.population_config.serialise(config)
    assert restored['search_space']['constraints'] == settings
    assert 'constraints' not in restored
    assert PopulationConfig(restored).constraints.indices == [0]
    config['constraints'] = config['search_space'].pop('constraints')
    with pytest.raises(ValueError, match='Move population.constraints'):
        PopulationConfig(config)


def test_explicit_empty_runtime_cannot_override_required_frozen_atoms():
    constraints = fixed()
    rt = runtime()
    rt['executor']['parameters']['setup']['constraints'] = []
    assert constraints.prepare_runtime(rt) == rt
    policy = SearchSpace()
    policy.population_constraints = constraints
    policy.bind_runtime(rt)
    with pytest.raises(ValueError, match='superset'):
        policy.fixed_indices(candidate())


@pytest.mark.parametrize('expression,valid', [('index 0 2', True), ('index 1', False)])
def test_runtime_shorthand_enforces_population_superset(expression, valid):
    constraints = fixed()
    rt = runtime()
    rt['executor']['parameters']['setup'] = {'constraint': expression}
    assert constraints.prepare_runtime(rt) == rt
    policy = SearchSpace()
    policy.population_constraints = constraints
    policy.bind_runtime(rt)
    if valid:
        assert policy.fixed_indices(candidate()) == [0, 2]
    else:
        with pytest.raises(ValueError, match='superset'):
            policy.fixed_indices(candidate())
