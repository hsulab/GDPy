"""Translate the public population layout to engine configuration."""
import copy
from collections.abc import Mapping

SPACE_KEYS = {'periodic', 'substrate', 'composition', 'cell', 'groups', 'particles', 'restraints', 'thanos'}


def normalise_population(params):
    result = copy.deepcopy(dict(params))
    modern = 'search_size' in result or bool(set(result.get('search_space', {})) & SPACE_KEYS)
    if not modern:
        return result, False
    space = result.get('search_space', {})
    if not isinstance(space, Mapping) or set(space) - SPACE_KEYS:
        raise ValueError('Invalid population.search_space settings.')
    size = result.pop('search_size', {})
    if not isinstance(size, Mapping) or set(size) - {'initial', 'generation', 'retained'}:
        raise ValueError('Invalid population.search_size settings.')
    for key in ('initial', 'generation'):
        if key in result:
            raise ValueError(f'Move population.{key} under search_size.')
        if key in size:
            result[key] = size[key]
    if 'retained' in size:
        result['retained_size'] = size['retained']
    for public, internal in [('periodic','periodic'), ('particles','search_units'), ('thanos','thanos')]:
        if internal in result:
            raise ValueError(f'Move population.{internal} under search_space.')
        if public in space:
            result[internal] = space[public]
    result['search_space'] = space.get('groups', {})
    return result, True


def serialise_population(result, space):
    result = copy.deepcopy(result)
    output_space = copy.deepcopy(space)
    output_space['groups'] = result.pop('search_space', {})
    output_space['particles'] = result.pop('search_units')
    output_space['periodic'] = result.pop('periodic', True)
    if 'thanos' in result:
        output_space['thanos'] = result.pop('thanos')
    result['search_space'] = output_space
    result['search_size'] = dict(initial=result.pop('initial'), generation=result.pop('generation'),
                                 retained=result.pop('retained_size'))
    return result


def completion_builders(entries):
    import math
    if not isinstance(entries, list) or not entries:
        raise ValueError('completion.builders must be a nonempty list of mappings.')
    parsed = []
    for item in entries:
        if not isinstance(item, Mapping) or set(item) - {'name', 'proportion', 'maximum_attempts'}:
            raise ValueError('completion.builders entries accept name, proportion, maximum_attempts.')
        proportion = item.get('proportion', 1.0)
        if not isinstance(proportion, (float, int)) or isinstance(proportion, bool) or not math.isfinite(proportion) or proportion <= 0:
            raise ValueError('completion builder proportion must be finite and positive.')
        name = item.get('name')
        if not isinstance(name, str) or not name or any(p['builder'] == name for p in parsed):
            raise ValueError('completion builders require distinct nonempty names.')
        parsed.append(dict(builder=name, proportion=float(proportion),
                           **({'maximum_attempts': item['maximum_attempts']} if 'maximum_attempts' in item else {})))
    scale = max(item['proportion'] for item in parsed)
    total = sum(item['proportion'] / scale for item in parsed)
    for item in parsed:
        item['proportion'] = (item['proportion'] / scale) / total
    return parsed
