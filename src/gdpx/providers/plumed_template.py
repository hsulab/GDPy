"""Strict, non-executable substitutions for native PLUMED input files."""

import math
import re
from collections.abc import Mapping
from pathlib import Path

from .errors import ProviderConfigurationError

_PLACEHOLDER = re.compile(r'\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}')


def render_plumed_template(value):
    """Render a template mapping into immutable-plan-ready input lines."""
    if not isinstance(value, Mapping):
        return value
    if set(value) - {'template', 'parameters'} or 'template' not in value:
        raise ProviderConfigurationError('PLUMED template requires template and optional parameters.')
    path = value['template']
    if not isinstance(path, (str, Path)):
        raise ProviderConfigurationError('PLUMED template must be a file path.')
    text = Path(path).read_text()
    params = value.get('parameters', {})
    if not isinstance(params, Mapping):
        raise ProviderConfigurationError('PLUMED template parameters must be a mapping.')
    names = set(_PLACEHOLDER.findall(text))
    if names != set(params):
        raise ProviderConfigurationError(
            f'PLUMED template parameters mismatch: missing={sorted(names-set(params))}, '
            f'unused={sorted(set(params)-names, key=str)}.')
    rendered = {}
    for name, item in params.items():
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise ProviderConfigurationError(f'PLUMED parameter {name} must be a string or number.')
        if isinstance(item, float) and not math.isfinite(item):
            raise ProviderConfigurationError(f'PLUMED parameter {name} must be finite.')
        item = str(item)
        if any(c in item for c in ('\n', '\r', '{{', '}}')):
            raise ProviderConfigurationError(f'PLUMED parameter {name} must be a single literal value.')
        rendered[name] = item
    text = _PLACEHOLDER.sub(lambda match: rendered[match[1]], text)
    if '{{' in text or '}}' in text:
        raise ProviderConfigurationError('Malformed PLUMED placeholder; use {{name}}.')
    return text.splitlines(keepends=True)


def resolve_plumed_template_paths(value, base):
    """Resolve only explicit PLUMED template paths relative to the YAML file."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'plumed' and isinstance(item, dict) and isinstance(item.get('template'), str):
                path = Path(item['template'])
                if not path.is_absolute():
                    item['template'] = str((base / path).resolve())
            resolve_plumed_template_paths(item, base)
    elif isinstance(value, list):
        for item in value:
            resolve_plumed_template_paths(item, base)
