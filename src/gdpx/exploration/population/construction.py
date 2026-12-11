"""Population-owned construction defaults and cell consistency checks."""
import copy
from collections.abc import Mapping

import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.io import read


def fixed_cell(spec):
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        unknown = set(spec) - {'vectors', 'volume', 'bounds'}
        if unknown or ('vectors' in spec and set(spec) != {'vectors'}):
            raise ValueError('cell accepts vectors or variable-cell volume/bounds.')
        if 'vectors' not in spec:
            if 'volume' in spec and (not np.isfinite(spec['volume']) or spec['volume'] <= 0):
                raise ValueError('cell.volume must be finite and positive.')
            return None
        spec = spec['vectors']
    cell = Cell.new(spec)
    if not np.isfinite(cell.array).all() or cell.rank != 3 or abs(cell.volume) < 1e-12:
        raise ValueError('cell must define a finite, full-rank simulation cell.')
    return cell


def reconcile_cell(atoms, spec, periodic):
    target = fixed_cell(spec)
    if target is not None:
        if not np.any(atoms.cell.array):
            atoms.set_cell(target, scale_atoms=False)
        elif not np.allclose(atoms.cell.array, target.array, rtol=1e-7, atol=1e-7):
            raise ValueError('Structure cell conflicts with search_space.cell; coordinates were not scaled.')
    if periodic and atoms.cell.rank != 3:
        raise ValueError('Periodic candidates require a complete cell; supply search_space.cell.')
    if isinstance(spec, Mapping) and 'vectors' not in spec:
        from gdpx.structures.geometry.ga import CellBounds
        if not CellBounds(spec.get('bounds', {})).is_within_bounds(atoms.cell):
            raise ValueError('Candidate cell is outside search_space.cell.bounds.')


class ConstructionSpace:
    def __init__(self, definition, periodic):
        self.definition = copy.deepcopy(definition)
        self.periodic = periodic
        self.cell_spec = definition.get('cell')
        self.cell = fixed_cell(self.cell_spec)
        self.substrate = None
        source = definition.get('substrate')
        if source is not None:
            if isinstance(self.cell_spec, Mapping) and 'vectors' not in self.cell_spec:
                raise ValueError('A substrate requires a fixed cell, not variable-cell generation settings.')
            frames = [source.copy()] if isinstance(source, Atoms) else read(source, ':')
            if len(frames) != 1:
                raise ValueError('search_space.substrate must contain exactly one structure.')
            self.substrate = frames[0].copy()
            from gdpx.structures.roles import mark_substrate
            from gdpx.structures.tags import ensure_fragment_tags
            mark_substrate(self.substrate)
            ensure_fragment_tags(self.substrate)
            reconcile_cell(self.substrate, self.cell_spec, periodic)
            self.substrate.set_pbc(periodic)

    def builder_config(self, config):
        config = copy.deepcopy(config)
        method = config.get('method', 'direct')
        if method in {'random_structure_improved', 'random_bulk', 'adsorbate_insertion'}:
            if 'composition' in self.definition:
                config.setdefault('composition', copy.deepcopy(self.definition['composition']))
        if method == 'random_bulk':
            if self.substrate is not None:
                raise ValueError('random_bulk cannot inherit a substrate; use random_structure_improved.')
            if self.cell_spec is not None and 'box' not in config:
                config['box'] = self.cell.array.tolist() if self.cell is not None else copy.deepcopy(self.cell_spec)
        elif method in {'random_structure_improved', 'adsorbate_insertion'}:
            if self.substrate is not None and 'substrates' not in config:
                config['substrates'] = [self.substrate.copy()]
            if self.cell is not None:
                config.setdefault('box', self.cell.array.tolist())
            elif self.cell_spec is not None:
                raise ValueError(f'{method} requires a fixed cell; variable cells require random_bulk.')
            elif self.substrate is not None and self.substrate.cell.rank == 3:
                config.setdefault('box', self.substrate.cell.array.tolist())
        return config

    def prepare_candidate(self, atoms):
        # Direct builders load whole candidates; never append the substrate again.
        spec = self.cell_spec
        if spec is None and self.substrate is not None:
            spec = self.substrate.cell.array
        reconcile_cell(atoms, spec, self.periodic)
        from gdpx.structures.roles import role_arrays, set_roles
        from gdpx.structures.tags import validate_fragment_tags
        validate_fragment_tags(atoms)
        roles = role_arrays(atoms)
        size = len(self.substrate) if self.substrate is not None else 0
        if roles is None:
            if size:
                raise ValueError('Supported seeds require explicit is_substrate and is_buffer arrays; migrate old seeds explicitly.')
            set_roles(atoms, np.zeros(len(atoms), bool))
        self.validate_substrate(atoms)

    def validate_substrate(self, atoms):
        from gdpx.structures.roles import role_arrays
        roles = role_arrays(atoms)
        if roles is None:
            raise ValueError('Candidate is missing substrate/buffer membership.')
        if self.substrate is not None:
            size = len(self.substrate)
            if (len(atoms) < size or not np.array_equal(atoms.numbers[:size], self.substrate.numbers)
                    or not np.array_equal(roles['is_substrate'], np.arange(len(atoms)) < size)
                    or not np.array_equal(roles['is_buffer'][:size], self.substrate.arrays['is_buffer'])
                    or np.any(roles['is_buffer'][size:])):
                raise ValueError('Candidate changed substrate identity, order, or buffer membership.')

    def search_reference(self, builders, fallback, seed):
        """Supply GA geometry from the search definition, independent of builder choice."""
        from types import SimpleNamespace
        from gdpx.structures.geometry.composition import CompositionSpace
        from gdpx.structures.geometry.spatial import get_bond_distance_dict
        numbers = set()
        composition = self.definition.get('composition')
        if composition is not None:
            numbers.update(CompositionSpace(composition).get_chemical_numbers())
        substrate = self.substrate
        if substrate is None:
            substrate = Atoms(cell=self.cell, pbc=self.periodic)
        numbers.update(substrate.numbers)
        # Include local composition overrides and direct seeds in the chemical alphabet.
        for builder in builders.values():
            if hasattr(builder, '_compspec'):
                numbers.update(builder._compspec.get_chemical_numbers())
            if builder.name == 'direct':
                for frame in getattr(builder, '_population_source_run', builder.run)():
                    numbers.update(frame.numbers)
        if not numbers:
            return fallback
        reference = SimpleNamespace(name='search_space', use_tags=True, random_seed=seed,
            _substrate=substrate, covalent_ratio=[.8,2.],
            get_bond_distance_dict=lambda ratio=1.: get_bond_distance_dict(sorted(numbers), ratio=ratio))
        if isinstance(self.cell_spec, Mapping) and self.cell is None:
            from gdpx.structures.builders.random_bulk import get_random_cell_params
            count, _, bounds, _, _ = get_random_cell_params(self.cell_spec)
            reference.number_of_variable_cell_vectors = count
            reference.cell_bounds = bounds
        return reference
