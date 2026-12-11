"""Persistent atom roles, independent of fragment identities and coordinates."""
import numpy as np

ROLE_ARRAYS = ('is_substrate', 'is_buffer')
KEY = 'search_space'


def role_arrays(atoms):
    saved = atoms.info.get('data', {}).get(KEY, {})
    if saved and not all(key in saved for key in ROLE_ARRAYS):
        raise ValueError('Legacy search membership: migrate seeds with migrate_legacy_tags and start a new search directory.')
    result = {}
    for name in ROLE_ARRAYS:
        value = atoms.arrays.get(name, saved.get(name))
        if value is None:
            if result or any(key in atoms.arrays for key in ROLE_ARRAYS):
                raise ValueError('Both is_substrate and is_buffer arrays are required.')
            return None
        value = np.asarray(value)
        if value.shape != (len(atoms),) or value.dtype.kind != 'b':
            raise ValueError(f'{name} must be a boolean array with one value per atom.')
        result[name] = value.copy()
    if np.any(result['is_buffer'] & ~result['is_substrate']):
        raise ValueError('is_buffer must be a subset of is_substrate.')
    return result


def set_roles(atoms, substrate, buffer=None):
    substrate = np.asarray(substrate, dtype=bool)
    buffer = np.zeros(len(atoms), bool) if buffer is None else np.asarray(buffer, dtype=bool)
    if substrate.shape != (len(atoms),) or buffer.shape != (len(atoms),) or np.any(buffer & ~substrate):
        raise ValueError('Invalid substrate/buffer membership.')
    atoms.set_array('is_substrate', substrate.copy())
    atoms.set_array('is_buffer', buffer.copy())
    for name in ('gdpx_active', 'gdpx_buffer', 'gdpx_environ', 'gdpx_frozen', 'is_environ'):
        atoms.arrays.pop(name, None)
    persist_roles(atoms)


def persist_roles(atoms):
    values = role_arrays(atoms)
    if values is not None:
        atoms.info['data'] = dict(atoms.info.get('data', {}),
                                 search_space={key: value.tolist() for key, value in values.items()})


def membership(atoms):
    values = role_arrays(atoms)
    if values is None:
        return None
    support, buffer = values['is_substrate'], values['is_buffer']
    return dict(active=~support, buffer=buffer, environ=support & ~buffer)


def substrate_mask(atoms):
    values = role_arrays(atoms)
    return np.zeros(len(atoms), bool) if values is None else values['is_substrate']


def operator_mask(atoms):
    """Private selection for legacy GA kernels; no tag value encodes mobility."""
    selected = atoms.arrays.get('_gdpx_selected')
    return ~substrate_mask(atoms) if selected is None else selected


def mark_substrate(atoms):
    """A builder's supplied support is entirely substrate; buffer defaults false."""
    buffer = atoms.arrays.get('is_buffer', np.zeros(len(atoms), bool))
    if np.asarray(buffer).dtype.kind != 'b':
        raise ValueError('is_buffer must be a boolean array.')
    set_roles(atoms, np.ones(len(atoms), bool), buffer)
