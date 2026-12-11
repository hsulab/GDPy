"""Identity-bound backend constraints using the current runtime and atom-role schema."""
from types import SimpleNamespace
import tarfile

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLength

from gdpx.execution.constraints import resolve_calculation_constraint, restore_calculation_constraints
from gdpx.execution.driver import BaseDriver
from gdpx.structures.roles import set_roles, membership


def seed():
    atoms = Atoms('TiOOH', positions=[[0, 0, 1], [2, 0, 2], [0, 0, 4], [0, 0, 5]],
                  cell=[12]*3, pbc=True, tags=[10, 11, 12, 12])
    set_roles(atoms, [True, True, False, False], [False, True, False, False])
    return atoms


@pytest.mark.parametrize('archive_kind', [None, 'gz', 'zst'])
def test_backend_reload_restores_fixed_identity_and_roles(tmp_path, archive_kind):
    original = seed()
    directory = tmp_path / 'cand0'
    assert resolve_calculation_constraint(original, 'zbot 1', directory) == 'index 0'
    output = Atoms(original.symbols, positions=original.positions, cell=original.cell, pbc=True)
    output.positions[2:, 2] = [.1, .2]
    output.info['step'] = 0
    output.set_constraint([FixBondLength(2, 3), FixAtoms(indices=[2])])
    archive = None
    if archive_kind:
        archive = tmp_path / ('cand.tar.' + archive_kind)
        if archive_kind == 'gz':
            with tarfile.open(archive, 'w:gz') as stream:
                stream.add(directory, arcname='cand0')
        else:
            from gdpx.utils.archive import create_zstd_archive
            create_zstd_archive(archive, [(directory, 'cand0')])
        # Prove restoration comes from the archive, not the original directory.
        (directory / '_meta' / 'constraint.json').unlink()
    driver = SimpleNamespace(directory=directory, setting=SimpleNamespace(dump_period=1),
                             _debug=lambda *args: None,
                             _read_a_single_trajectory=lambda *args, **kwargs: [output])
    frames = BaseDriver._aggregate_trajectories(driver, archive_path=archive)
    assert len(frames) == 1
    assert isinstance(output.constraints[0], FixBondLength(2, 3).__class__)
    assert output.constraints[1].get_indices().tolist() == [0]
    np.testing.assert_array_equal(membership(output)['active'], [False, False, True, True])
    np.testing.assert_array_equal(membership(output)['buffer'], [False, True, False, False])
    wrong = Atoms('OOOO')
    with pytest.raises(ValueError, match='identity or ordering'):
        restore_calculation_constraints([wrong], directory, archive)


def test_old_metadata_and_explicit_empty_constraints(tmp_path):
    atoms = Atoms('Cu2')
    expression = 'not (tag 0 or not tag 0)'
    resolve_calculation_constraint(atoms, expression, tmp_path)
    atoms.set_constraint(FixAtoms(indices=[0]))
    restore_calculation_constraints([atoms], tmp_path)
    assert atoms.constraints[0].get_indices().tolist() == []
    assert membership(atoms) is None


def test_no_metadata_leaves_backend_constraints_intact(tmp_path):
    atoms = seed()
    atoms.set_constraint(FixAtoms(indices=[1]))
    restore_calculation_constraints([atoms], tmp_path)
    assert atoms.constraints[0].get_indices().tolist() == [1]


def test_constraint_metadata_survives_checkpoint(tmp_path):
    directory = tmp_path / 'cand0'
    resolve_calculation_constraint(seed(), 'zbot 1', directory)
    (directory / 'traj.xyz').write_text('placeholder')
    driver = SimpleNamespace(directory=directory, _debug=lambda *args: None)
    checkpoint = BaseDriver._save_checkpoint(driver)
    assert (directory / '_meta' / 'constraint.json').exists()
    assert (checkpoint / 'traj.xyz').exists()
