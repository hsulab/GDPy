import copy
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from gdpx.exploration.population.population import compute_population_fitness
from gdpx.exploration.population.fitness import normalise_fitness
from gdpx.exploration.factory import create_exploration


def candidates(scores):
    result = []
    for index, score in enumerate(scores):
        atoms = Atoms('Cu')
        atoms.info.update(confid=index, key_value_pairs={'raw_score': score})
        result.append(atoms)
    return result


def test_default_weights_match_previous_formula():
    scores = np.array([-3., 1., 8.])
    expected = .5 * (1 - np.tanh(2 * (scores - scores.max()) / (scores.min() - scores.max()) - 1))
    expected /= np.sqrt([1, 4, 9])
    expected /= np.sqrt([4, 1, 16])
    actual = compute_population_fitness(candidates(scores), {1: 3, 2: 8}, participation_counts={0: 3, 2: 15})
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_custom_transform_and_penalties():
    settings = dict(steepness=4., midpoint=.25, similarity_exponent=1., participation_exponent=0.)
    expected = .5 * (1 + np.tanh(4 * (np.array([0., .5, 1.]) - .25))) / [1, 2, 3]
    actual = compute_population_fitness(candidates([0, 1, 2]), {1: 1, 2: 2},
                                       participation_counts={0: 100}, settings=settings)
    np.testing.assert_allclose(actual, expected)
    assert compute_population_fitness(candidates([1, 1]), {1: 3}).tolist() == [1., .5]


@pytest.mark.parametrize('settings', [[], {'method': 'unknown'}, {'extra': 1},
    {'steepness': 0}, {'steepness': float('nan')}, {'midpoint': 2},
    {'similarity_exponent': -1}, {'participation_exponent': True}])
def test_invalid_fitness_rejected(settings):
    with pytest.raises(ValueError):
        normalise_fitness(settings)


def recipe(method):
    strategy = dict(method=method, convergence={'generation': 1})
    if method == 'basin_hopping':
        strategy.update(steps_per_chain=1, operators=[{'method': 'multi_move'}])
    if method == 'simulated_annealing':
        strategy.update(temperatures=[[600, 300]], simulation=dict(provider='ase', method='md',
            parameters=dict(setup={'ensemble': {'method': 'nvt'}, 'timestep': 1.,
                                  'regulator': {'name': 'berendsen', 'parameters': {'Tdamp': 10}}},
                            stop={'steps': 2})))
    return dict(method='global_optimisation', population=dict(
        search_space=dict(periodic=False, composition={'Cu': 2}, cell=[10]*3),
        search_size=dict(initial={'total_size': 2}, generation={'total_size': 1}),
        objective=dict(target='formation_energy', chemical_potentials={'Cu': -3.}),
        fitness=dict(steepness=3., similarity_exponent=0.)), strategy=strategy)


def engine_for(config):
    result = create_exploration(config)
    return result[0] if isinstance(result, list) else result


@pytest.mark.parametrize('method', ['genetic_algorithm', 'basin_hopping', 'simulated_annealing'])
def test_objective_and_fitness_roundtrip(method):
    config = recipe(method)
    original = copy.deepcopy(config)
    engine = engine_for(config)
    assert config == original
    assert engine.objective == config['population']['objective']
    assert engine.population.fitness['steepness'] == 3.
    assert engine.population.fitness['similarity_exponent'] == 0.
    engine.runtime_as_dict = lambda: {}
    saved = engine.as_dict()
    assert 'objective' not in saved['strategy']
    assert saved['population']['objective'] == engine.objective
    assert saved['population']['fitness'] == engine.population.fitness
    saved.pop('runtime')
    restored = engine_for(saved)
    assert restored.objective == engine.objective
    assert restored.population.fitness == engine.population.fitness


def test_legacy_objective_and_conflict():
    config = recipe('genetic_algorithm')
    config['strategy']['objective'] = config['population']['objective']
    with pytest.raises(ValueError, match='not both'):
        engine_for(config)
    config['population'].pop('objective')
    assert engine_for(config).objective == config['strategy']['objective']


def test_chemical_potential_broadcast_uses_population_objective():
    config = recipe('genetic_algorithm')
    config['population']['objective']['chemical_potentials']['Cu'] = [-3., -4.]
    engines = create_exploration(config)
    assert [engine.objective['chemical_potentials']['Cu'] for engine in engines] == [-3., -4.]


def test_selectors_use_population_fitness():
    from gdpx.exploration.genetic_algorithm.selection import GeneticParentSelector
    from gdpx.exploration.basin_hopping.selection import HoppingStartSelector
    class Capture:
        def choice(self, values, **kwargs):
            self.probabilities = kwargs['p']
            return np.array([0])
    rng = Capture()
    population = SimpleNamespace(candidates=candidates([0, 1, 2]), similarity_counts={0: 20},
                                 fitness=normalise_fitness(dict(steepness=4, similarity_exponent=0,
                                                               participation_exponent=0)))
    ga = GeneticParentSelector(rng)
    ga.participation = {2: 100}
    expected = compute_population_fitness(population.candidates, settings=population.fitness)
    np.testing.assert_allclose(ga._weights(population, True), expected)
    HoppingStartSelector(rng).select(population, 1)
    np.testing.assert_allclose(rng.probabilities, expected / expected.sum())
