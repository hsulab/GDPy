"""Shared semantics, disjoint swaps, scope, and rollback for multi operators."""
import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from gdpx.sampling import parse_operators
from gdpx.exploration.genetic_algorithm.operators import instantiate_a_genetic_operator
from gdpx.exploration.population.search_space import SearchSpace
from gdpx.structures.roles import set_roles


def parent():
    atoms = Atoms('Cu4Ni4', positions=[[3*i, 2, 2] for i in range(8)],
                  tags=np.arange(1, 9), cell=[30]*3)
    atoms.info['confid'] = 1
    return atoms


def run(kind, method, atoms, **kwargs):
    config = dict(method=method, restraints=[], **kwargs)
    if kind == 'ga':
        op = instantiate_a_genetic_operator('mutation', config, dict(use_tags=True))
        op.rng = np.random.default_rng(7)
        child, _ = op.get_new_individual([atoms])
        return child
    op = parse_operators([config])[0][0]
    proposal = op.propose(atoms, np.random.default_rng(7))
    child = atoms.copy() if proposal.valid else None
    if proposal.valid:
        proposal.rollback()
    return child


@pytest.mark.parametrize('method', ['multi_move', 'multi_swap'])
def test_ga_bh_geometry_and_parent_preservation(method):
    atoms = parent()
    before = atoms.positions.copy()
    # Shared selection order and RNG give identical proposals.
    ga = run('ga', method, atoms, fraction=1.)
    bh = run('bh', method, atoms, fraction=1.)
    np.testing.assert_allclose(ga.positions, bh.positions)
    np.testing.assert_array_equal(atoms.positions, before)
    np.testing.assert_array_equal(ga.get_tags(), atoms.get_tags())


@pytest.mark.parametrize('kind', ['ga', 'bh'])
def test_multi_move_bounds_rigid_fragments_and_filter(kind):
    atoms = Atoms('HHOHHO', positions=[[1,1,1],[1.7,1,1],[1,2,1],
                 [8,8,8],[8.7,8,8],[8,9,8]], tags=[1]*3+[2]*3, cell=[30]*3)
    atoms.info['confid'] = 1
    child = run(kind, 'multi_move', atoms, fraction=1., max_disp=.3, particles=['H2O'])
    displacement = child.positions-atoms.positions
    assert np.all(np.linalg.norm(displacement, axis=1) <= .3)
    np.testing.assert_allclose(displacement[:3], np.tile(displacement[0], (3,1)))
    assert run(kind, 'multi_move', atoms, particles=['Cu']) is None


@pytest.mark.parametrize('kind', ['ga', 'bh'])
@pytest.mark.parametrize('fraction,count', [(.01,2),(.5,4),(1.,8)])
def test_multi_swap_fraction_counts_participants(kind, fraction, count):
    atoms = parent()
    child = run(kind, 'multi_swap', atoms, fraction=fraction)
    changed = np.flatnonzero(np.any(child.positions != atoms.positions, axis=1))
    assert len(changed) == count
    # Each selected atom receives one other-species atom's original position.
    for i in changed:
        other = np.flatnonzero(np.all(atoms.positions == child.positions[i], axis=1))[0]
        assert atoms.numbers[i] != atoms.numbers[other]
        np.testing.assert_array_equal(child.positions[other], atoms.positions[i])


@pytest.mark.parametrize('kind', ['ga', 'bh'])
def test_swap_caps_by_available_partners_and_respects_pairs(kind):
    atoms = parent()
    atoms.numbers[:] = 29
    atoms.numbers[-1] = 28
    child = run(kind, 'multi_swap', atoms, fraction=1., particles=[['Cu','Ni']])
    assert np.count_nonzero(np.any(child.positions != atoms.positions, axis=1)) == 2
    assert run(kind, 'multi_swap', atoms, particles=[['Cu','O']]) is None


@pytest.mark.parametrize('method', ['multi_move', 'multi_swap'])
def test_scopes_constraints_and_serialisation(method):
    atoms = parent()
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.set_tags([10,11,12,13,14,15,16,17])
    set_roles(atoms, [False,False,True,True,False,False,True,True])
    policy = SearchSpace()
    op = parse_operators([dict(method=method, fraction=1., restraints=[])])[0][0]
    op.search_space = policy
    op.use_fragments = True
    original = atoms.positions.copy()
    proposal = op.propose(atoms, np.random.default_rng(3))
    assert proposal.valid
    np.testing.assert_array_equal(atoms.positions[[0,2,3,6,7]], original[[0,2,3,6,7]])
    proposal.rollback()
    np.testing.assert_array_equal(atoms.positions, original)
    assert parse_operators([op.as_dict()])[0][0].as_dict() == op.as_dict()


@pytest.mark.parametrize('kind', ['ga', 'bh'])
@pytest.mark.parametrize('method', ['multi_move','multi_swap'])
@pytest.mark.parametrize('fraction', [0, -1, 1.1, float('nan'), float('inf'), True])
def test_invalid_fraction(kind, method, fraction):
    with pytest.raises(ValueError, match='fraction'):
        run(kind, method, parent(), fraction=fraction)


def test_legacy_names_require_migration():
    with pytest.raises(ValueError, match='multi_move'):
        parse_operators([dict(method='rattle')])
    for old, new in [('rattle','multi_move'), ('swap','multi_swap')]:
        with pytest.raises(ValueError, match=new):
            instantiate_a_genetic_operator('mutation', dict(method=old), {})


@pytest.mark.parametrize('kind', ['ga', 'bh'])
def test_multi_swap_translates_different_size_molecules_rigidly(kind):
    atoms = Atoms('H2OH', positions=[[1,1,1],[1.7,1,1],[1,2,1],[8,8,8]],
                  tags=[1,1,1,2], cell=[30]*3)
    atoms.info['confid'] = 1
    child = run(kind, 'multi_swap', atoms, particles=[['H2O','H']], fraction=1.)
    assert child is not None
    np.testing.assert_allclose(child.positions[:3].mean(axis=0), atoms.positions[3])
    np.testing.assert_allclose(child.positions[3], atoms.positions[:3].mean(axis=0))
    np.testing.assert_allclose(child.positions[:3]-child.positions[0],
                               atoms.positions[:3]-atoms.positions[0])


@pytest.mark.parametrize('method', ['multi_move', 'multi_swap'])
def test_ga_scope_and_atomic_mode(method):
    atoms = parent()
    atoms.set_tags([1]*4 + [2]*4)
    atoms.set_constraint(FixAtoms(indices=[0]))
    before = atoms.positions.copy()
    atoms.set_tags([10,10,10,11,12,12,12,13])
    set_roles(atoms, [False,False,False,True,False,False,False,True])
    policy = SearchSpace()
    op = instantiate_a_genetic_operator('mutation', dict(method=method, fraction=1.,
        restraints=[], scope='active or buffer'), dict(search_space=policy, use_tags=False))
    op.rng = np.random.default_rng(7)
    child, _ = op.get_new_individual([atoms])
    assert child is not None
    np.testing.assert_array_equal(child.positions[[0,3,7]], before[[0,3,7]])
    np.testing.assert_array_equal(atoms.positions, before)
    np.testing.assert_array_equal(child.get_tags(), atoms.get_tags())


def test_multi_swap_restraint_failure_rolls_back_all_pairs():
    atoms = parent()
    original = atoms.positions.copy()
    op = parse_operators([dict(method='multi_swap', fraction=1., restraints=[
        dict(name='geometric', covalent_ratio=[10.,20.])])])[0][0]
    proposal = op.propose(atoms, np.random.default_rng(7))
    assert not proposal.valid and proposal.closed
    np.testing.assert_array_equal(atoms.positions, original)
