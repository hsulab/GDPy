import collections
import copy
import numpy as np

from ase import Atoms


def get_tags_per_species(
    atoms: Atoms,
) -> dict[str, list[tuple[int, list[int]]]]:
    """Get tags per species.

    Args:
        atoms: An Atoms object with tags.

    Returns:
        A dict with chemical_formula as the key and the nested dict with
        atom indices to form the molecule.

    Example:

        .. code-block:: python

            >>> atoms = Atoms("PtPtPtCOCO")
            >>> tags = [0, 0, 0, 1, 1, 2, 2]  # or incontiguous [0,0,0,1,2,1,2]
            >>> atoms.set_tags(tags)
            >>> get_tags_per_species(atoms)
            >>> {'Pt3': [(0, [0,1,2])], 'CO': [(1, [3,4]), (2, [5,6])]}

    """
    # Get tags which is all zero for default
    tags = atoms.get_tags()

    # Group all indices by tags
    tag_to_indices: dict[int, list[int]] = {}
    for idx, tag in enumerate(tags):
        tag = int(tag)
        if tag not in tag_to_indices:
            tag_to_indices[tag] = []
        tag_to_indices[tag].append(idx)

    # Sort tags so output is deterministic
    tags_dict: dict[str, list[tuple[int, list[int]]]] = {}
    for tag in sorted(tag_to_indices.keys()):
        atomic_indices = sorted(tag_to_indices[tag])

        # Build sub-Atoms object
        entity = atoms[atomic_indices]
        assert isinstance(entity, Atoms)
        formula = entity.get_chemical_formula()

        if formula not in tags_dict:
            tags_dict[formula] = []

        tags_dict[formula].append((tag, atomic_indices))

    return tags_dict


def reassign_tags_by_species(atoms: Atoms) -> Atoms:
    """Order fragments by species and their atoms by element, preserving geometry."""
    from gdpx.structures.roles import substrate_mask, persist_roles
    from gdpx.structures.tags import allocate_tags
    support = substrate_mask(atoms)
    tags = atoms.get_tags()
    # Never split a cross-role fragment when renumbering. Its substrate IDs stay.
    held = set(tags[support])
    active = np.flatnonzero(~support)
    particles = []
    for tag in set(tags[active]):
        indices = [i for i in active if tags[i] == tag]
        particles.append((atoms[indices].get_chemical_formula(), int(tag),
                          sorted(indices, key=lambda i: atoms.numbers[i])))
    particles.sort(key=lambda item: (item[0], item[1]))
    ordered = [i for _, _, indices in particles for i in indices]
    order = np.arange(len(atoms))
    order[active] = ordered
    result = atoms[order]
    new_tags = result.get_tags()
    free = [tag for _, tag, _ in particles if tag not in held]
    allocated = allocate_tags(held, len(free))
    mapping = dict(zip(free, allocated))
    for i in np.flatnonzero(~support):
        new_tags[i] = mapping.get(new_tags[i], new_tags[i])
    result.set_tags(new_tags)
    result.info = copy.deepcopy(atoms.info)
    persist_roles(result)
    return result


def sort_structures_by_tags(frames: list[Atoms]) -> list[Atoms]:
    """Sort atomic orders by their tags."""
    new_frames = []
    for atoms in frames:
        new_atoms = reassign_tags_by_species(atoms)
        new_frames.append(new_atoms)
    frames = new_frames

    return new_frames


def get_structure_chemical_notation(atoms: Atoms, chemical_types: list[str], padding_length: int = 4) -> str:
    """Get the chemical notation of a structure that can be sorted easily.

    Args:
        atoms: Atoms object.
        chemical_types: A list of chemical types sorted alphabetically.
        padding_length: The padding length of the number of each chemical type.

    Returns:
        A string of chemical notation.

    """
    counter = collections.Counter(atoms.get_chemical_symbols())

    notation = ""
    for k in chemical_types:
        num = counter.get(k, 0)
        if num >= 10**padding_length:
            raise RuntimeError(f"Too many atoms {num} for the padding length {padding_length}.")
        notation += f"{num:>0{padding_length}d}"

    return notation


def sort_structures_by_natoms_per_type(frames: list[Atoms], chemical_types: list[str]) -> list[Atoms]:
    """"""
    frames = sorted(
        frames,
        key=lambda a: get_structure_chemical_notation(a, chemical_types, padding_length=4),
    )

    return frames
