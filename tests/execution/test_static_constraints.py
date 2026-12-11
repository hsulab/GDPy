import pytest
from ase import Atoms
from gdpx.execution.constraints import resolve_calculation_constraint, saved_calculation_constraint


def test_dynamic_constraint_is_resolved_once_and_persisted(tmp_path):
    atoms = Atoms('Cu2', positions=[[1, 1, 1], [1, 1, 3]], cell=[10]*3, pbc=True)
    assert resolve_calculation_constraint(atoms, 'zbot 1', tmp_path) == 'index 0'
    atoms.positions[:, 2] = [4, 1]
    assert resolve_calculation_constraint(atoms, 'zbot 1', tmp_path) == 'index 0'
    assert saved_calculation_constraint(tmp_path, 'zbot 1') == 'index 0'
    with pytest.raises(ValueError, match='changed'):
        resolve_calculation_constraint(atoms, 'index 1', tmp_path)


def test_no_constraint_and_out_of_range(tmp_path):
    atoms = Atoms('Cu')
    assert resolve_calculation_constraint(atoms, None, tmp_path) is None
    assert not (tmp_path/'_meta').exists()
    with pytest.raises(ValueError, match='outside'):
        resolve_calculation_constraint(atoms, 'index 3', tmp_path)


def test_new_calculation_resolves_selection_again(tmp_path):
    atoms = Atoms('Cu2', positions=[[0, 0, 1], [0, 0, 3]])
    assert resolve_calculation_constraint(atoms, 'zbot 1', tmp_path) == 'index 0'
    atoms.positions[:, 2] = [3, 1]
    assert resolve_calculation_constraint(atoms, 'zbot 1', tmp_path, restart=False) == 'index 1'
    assert resolve_calculation_constraint(atoms, None, tmp_path, restart=False) is None
    assert not (tmp_path / '_meta' / 'constraint.json').exists()
