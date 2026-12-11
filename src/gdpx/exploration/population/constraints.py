"""Search-wide fixed substrate atoms, resolved once from the supplied substrate."""
import copy
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.geometry import find_mic

from gdpx.structures.groups import evaluate_group_expression
from gdpx.providers.configuration import EXECUTOR_PARAMETER_SECTIONS


class PopulationConstraints:
    tolerance = 1e-6  # Angstrom; comparison tolerance, not permission to relax these atoms.

    def __init__(self, settings, substrate):
        if settings is None:
            settings = []
        if not isinstance(settings, list):
            raise ValueError('population.constraints must be a list of fix_atoms mappings.')
        self.settings = copy.deepcopy(settings)
        self.substrate = substrate.copy() if substrate is not None else None
        self.indices = []
        if not settings:
            return
        if substrate is None:
            raise ValueError('population.constraints requires search_space.substrate.')
        if np.any(substrate.get_tags() != 0):
            raise ValueError('A constrained substrate must use tag 0 for all its atoms.')
        from .search_space import set_membership
        set_membership(self.substrate, dict(active=np.zeros(len(substrate), bool),
                                            buffer=np.zeros(len(substrate), bool)))
        selected = set()
        for item in settings:
            if not isinstance(item, Mapping) or set(item) != {'name', 'group'} or item['name'] != 'fix_atoms':
                raise ValueError('population.constraints supports only {name: fix_atoms, group: expression}.')
            if not isinstance(item['group'], str) or not item['group'].strip():
                raise ValueError('fix_atoms.group must be a non-empty substrate group expression.')
            indices = evaluate_group_expression(self.substrate, item['group'])
            if not indices or any(i < 0 or i >= len(substrate) for i in indices):
                raise ValueError('fix_atoms.group must select atoms within the supplied substrate.')
            selected.update(indices)
        self.indices = sorted(selected)
        if not np.isfinite(substrate.positions).all():
            raise ValueError('Constrained substrate positions must be finite.')

    def apply(self, atoms, source='candidate', *, template=False):
        """Verify the original substrate reference, then attach an ASE FixAtoms constraint."""
        if not self.indices:
            return
        reference = self.substrate
        size = len(reference)
        if (len(atoms) < size or not np.array_equal(atoms.numbers[:size], reference.numbers)
                or np.any(atoms.get_tags()[:size] != 0) or np.any(atoms.get_tags()[size:] == 0)):
            raise ValueError(f'{source}: constrained substrate atom order, identity, or tags changed.')
        if not template:
            if not np.array_equal(atoms.pbc, reference.pbc) or not np.allclose(atoms.cell, reference.cell, atol=1e-7, rtol=1e-7):
                raise ValueError(f'{source}: constrained substrate cell or periodicity changed.')
            vectors = atoms.positions[self.indices] - reference.positions[self.indices]
            if not np.isfinite(vectors).all():
                raise ValueError(f'{source}: frozen substrate positions must be finite.')
            if reference.pbc.any():
                vectors, _ = find_mic(vectors, reference.cell, reference.pbc)
            distances = np.linalg.norm(vectors, axis=1)
            moved = np.asarray(self.indices)[distances > self.tolerance]
            if len(moved):
                raise ValueError(f'{source}: frozen substrate atoms {moved.tolist()} moved; '
                                 f'maximum displacement {distances.max():.8g} Angstrom '
                                 f'exceeds {self.tolerance:g}.')
        fixed = set(self.indices)
        others = []
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                fixed.update(constraint.get_indices())
            else:
                others.append(constraint)
        atoms.set_constraint(others + [FixAtoms(indices=sorted(fixed))])

    def prepare_runtime(self, definition):
        """Inject population indices only when the runtime has no explicit constraint."""
        result = copy.deepcopy(definition)
        if not self.indices:
            return result
        parameters = result['executor'].setdefault('parameters', {})
        setup = parameters.setdefault('setup', {}) if set(parameters) & EXECUTOR_PARAMETER_SECTIONS else parameters
        fixed = 'index ' + ' '.join(map(str, self.indices))
        if setup.get('constraint') is None:
            setup['constraint'] = fixed
        return result

    def bind_directory(self, directory):
        """Persist the reference and reject changed constraints on restart."""
        directory = Path(directory)
        path = directory / 'population_constraints.json'
        snapshot = None
        if self.indices:
            snapshot = dict(version=1, settings=self.settings, indices=self.indices,
                            numbers=self.substrate.numbers.tolist(),
                            positions=self.substrate.positions[self.indices].tolist(),
                            cell=self.substrate.cell.array.tolist(), pbc=self.substrate.pbc.tolist())
        if path.exists():
            if json.loads(path.read_text()) != snapshot:
                raise ValueError('Population constraints or frozen substrate reference changed on restart.')
        elif snapshot is not None:
            database = directory / 'candidates.db'
            if database.exists():
                from ase.db import connect
                if connect(database).count():
                    raise ValueError('Cannot add population constraints to an existing search without a frozen reference.')
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(snapshot, stream)
            try:
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        if self.indices and (directory / 'candidates.db').exists():
            from ase.db import connect
            for row in connect(directory / 'candidates.db').select():
                if row.natoms:
                    self.apply(row.toatoms(), f'Restored candidate row {row.id}')
