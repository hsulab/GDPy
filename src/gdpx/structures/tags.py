"""Fragment IDs: 0--9 are reserved and never allocated to ordinary fragments."""
import numpy as np

FIRST_FRAGMENT_TAG = 10


def allocate_tags(existing=(), count=1):
    first = max(FIRST_FRAGMENT_TAG, max(map(int, existing), default=FIRST_FRAGMENT_TAG - 1) + 1)
    return np.arange(first, first + count, dtype=int)


def ensure_fragment_tags(atoms):
    if not atoms.has('tags'):
        atoms.set_tags(allocate_tags(count=len(atoms)))
    validate_fragment_tags(atoms)


def validate_fragment_tags(atoms):
    if len(atoms) and (not atoms.has('tags') or np.any(atoms.get_tags() < FIRST_FRAGMENT_TAG)):
        raise ValueError('Fragment tags 0--9 are reserved; assign IDs >= 10. '
                         'For old seeds, explicitly use migrate_legacy_tags and start a new search directory.')


def migrate_legacy_tags(atoms):
    """Explicitly convert old tag-zero substrate seeds; never migrate checkpoints."""
    from .roles import set_roles
    result = atoms.copy()
    old = atoms.get_tags()
    # Remove old cached membership only in this explicitly requested migration.
    data = dict(result.info.get('data', {}))
    data.pop('search_space', None)
    result.info['data'] = data
    set_roles(result, old == 0)
    remap = dict(zip(np.unique(old), allocate_tags(count=len(np.unique(old)))))
    result.set_tags([remap[tag] for tag in old])
    return result
