"""Configuration of base fitness and optional history penalties."""
from collections.abc import Mapping
from math import isfinite

FITNESS_METHODS = ('tanh', 'tanh+s', 'tanh+p', 'tanh+s+p')

DEFAULT_FITNESS = dict(method='tanh+s+p', steepness=2.0, midpoint=0.5,
                       similarity_exponent=0.5, participation_exponent=0.5)


def normalise_fitness(settings=None):
    if settings is None:
        return dict(DEFAULT_FITNESS)
    if not isinstance(settings, Mapping):
        raise ValueError('population.fitness must be a mapping.')
    if set(settings) - DEFAULT_FITNESS.keys():
        raise ValueError('Unknown population.fitness settings: ' + ', '.join(sorted(set(settings) - DEFAULT_FITNESS.keys())))
    result = dict(DEFAULT_FITNESS, **settings)
    if result['method'] not in FITNESS_METHODS:
        raise ValueError('population.fitness.method must be one of: ' + ', '.join(FITNESS_METHODS))
    for key in ('steepness', 'midpoint', 'similarity_exponent', 'participation_exponent'):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f'population.fitness.{key} must be a finite number.')
        if value < 0 or (key == 'steepness' and value == 0) or (key == 'midpoint' and value > 1):
            raise ValueError(f'Invalid population.fitness.{key}: {value}.')
        result[key] = float(value)
    return result
