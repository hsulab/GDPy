import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from gdpx.sampling import parse_operators
from gdpx.exploration.population.search_space import SearchSpace
from gdpx.structures.tags import migrate_legacy_tags


def fixture(scope='active', group='index 2', **kwargs):
    # H remains an active H particle although bonded to substrate O (tag 0).
    atoms = Atoms('OHO', positions=[[0, 0, 0], [0.97, 0, 0], [3, 0, 0]],
                  tags=[0, 1, 2], cell=[20]*3, pbc=True)
    atoms = migrate_legacy_tags(atoms)
    atoms.set_constraint(FixAtoms(indices=[0, 2]))
    settings = dict(method='bond_form', particles=['H'], scope=scope,
                    attach={'group': group})
    settings.update(kwargs)
    op = parse_operators([settings])[0][0]
    op.search_space = SearchSpace()
    return atoms, op


def test_substrate_bound_h_can_form_with_fixed_acceptor_and_rollback():
    atoms, op = fixture()
    before = {k: v.copy() for k, v in atoms.arrays.items()}
    proposal = op.propose(atoms, np.random.default_rng(4))
    assert proposal.valid
    assert proposal.metadata['bond_change']['pair'] == [2, 1]
    assert atoms.get_distance(1, 2, mic=True) == pytest.approx(.97)
    np.testing.assert_array_equal(atoms.positions[[0, 2]], before['positions'][[0, 2]])
    np.testing.assert_array_equal(atoms.get_tags(), before['tags'])
    proposal.rollback()
    for key, value in before.items():
        np.testing.assert_array_equal(atoms.arrays[key], value)
    assert parse_operators([op.as_dict()])[0][0].as_dict() == op.as_dict()


@pytest.mark.parametrize('scope,valid', [('active', True), ('active or buffer', True)])
def test_acceptors_intersect_scope(scope, valid):
    atoms, op = fixture(scope)
    op.search_space = SearchSpace()
    proposal = op.propose(atoms, np.random.default_rng(4))
    assert proposal.valid == valid
    if valid:
        proposal.rollback()


@pytest.mark.parametrize('group', ['index 0', 'index 1', 'symbol Cu'])
def test_environment_self_or_empty_sites_do_not_fall_back(group):
    atoms, op = fixture(group=group)
    before = atoms.positions.copy()
    assert not op.propose(atoms, np.random.default_rng(4)).valid
    np.testing.assert_array_equal(atoms.positions, before)


def test_fixed_moving_particle_is_skipped():
    atoms, op = fixture()
    atoms.set_constraint(FixAtoms(indices=[1]))
    assert not op.propose(atoms, np.random.default_rng(4)).valid


def test_shell_range_and_periodic_distance():
    atoms, op = fixture(attach={'group': 'index 2', 'radius_scale': [1.01, 1.1]})
    atoms.positions[0] = [5, 5, 5]  # Keep the stationary O pair outside the overlap limit.
    atoms.positions[1] = [19, 0, 0]
    atoms.positions[2] = [1, 0, 0]
    proposal = op.propose(atoms, np.random.default_rng(2))
    assert proposal.valid
    assert .97*1.01 <= atoms.get_distance(1, 2, mic=True) <= .97*1.1


@pytest.mark.parametrize('kwargs', [dict(bond=['H','O']), dict(acceptor_group='symbol O'),
    dict(attach={'method':'shell'}), dict(attach={'radius_scale':[1.3,1.]}),
    dict(attach={'group':''})])
def test_invalid_or_removed_arguments(kwargs):
    with pytest.raises((ValueError, TypeError)):
        fixture(**kwargs)
