"""Public fixed-atom constraints shared by runtimes and population searches."""
from collections.abc import Mapping

from .errors import ProviderConfigurationError


def fixed_atom_groups(settings):
    if not isinstance(settings, list):
        raise ProviderConfigurationError('constraints must be a list of fix_atoms mappings.')
    groups = []
    for item in settings:
        if not isinstance(item, Mapping) or set(item) != {'name', 'group'} or item['name'] != 'fix_atoms':
            raise ProviderConfigurationError('constraints supports only {name: fix_atoms, group: expression}.')
        group = item['group']
        if not isinstance(group, str) or not group.strip():
            raise ProviderConfigurationError('fix_atoms.group must be a non-empty group expression.')
        groups.append(group)
    return groups


def resolve_constraint_settings(parameters):
    """Resolve a fix_atoms list or its compatible singular runtime shorthand."""
    result = dict(parameters)
    if 'constraints' in result:
        if 'constraint' in result:
            raise ProviderConfigurationError('Use constraints or constraint, not both.')
        groups = fixed_atom_groups(result.pop('constraints'))
        if len(groups) == 1:
            result['constraint'] = groups[0]
        else:
            result['constraint'] = ' or '.join(f'({group})' for group in groups) if groups else 'not (tag 0 or not tag 0)'
    elif result.get('constraint') is not None:
        fixed_atom_groups([dict(name='fix_atoms', group=result['constraint'])])
    return result
