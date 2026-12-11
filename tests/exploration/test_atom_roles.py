import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from gdpx.structures.roles import set_roles, membership, role_arrays
from gdpx.structures.tags import allocate_tags, migrate_legacy_tags
from gdpx.structures.groups import evaluate_group_expression
from gdpx.exploration.population.search_space import SearchSpace
from gdpx.utils.atoms_tags import reassign_tags_by_species


def supported():
    atoms = Atoms('CuOHCu', positions=[[0,0,0], [3,0,0], [4,0,0], [6,0,0]],
                  tags=[12,10,11,13], cell=[20]*3)
    set_roles(atoms, [True,True,False,False], [False,True,False,False])
    return atoms


def test_roles_are_independent_of_tags_and_positions(tmp_path):
    atoms = supported()
    policy = SearchSpace()
    assert policy.select(atoms) == [2,3]
    assert policy.select(atoms, 'buffer') == [1]
    assert policy.select(atoms, 'environ', movable=True) == []
    assert evaluate_group_expression(atoms, 'not is_substrate') == [2,3]
    assert evaluate_group_expression(atoms, 'is_environ') == [0]
    atoms.set_tags([20,20,20,20])
    atoms.positions[:] += 5
    assert policy.select(atoms) == [2,3]
    write(tmp_path/'seed.xyz', atoms)
    loaded = read(tmp_path/'seed.xyz')
    assert set(loaded.info['data']['search_space']) == {'is_substrate','is_buffer'}
    assert policy.select(loaded, 'buffer') == [1]
    assert 'is_environ' not in loaded.arrays


def test_sort_preserves_substrate_and_cross_role_fragment():
    atoms = supported()
    atoms.set_tags([12,10,10,11])
    child = reassign_tags_by_species(atoms)
    np.testing.assert_array_equal(child.numbers[:2], atoms.numbers[:2])
    np.testing.assert_array_equal(child.positions[:2], atoms.positions[:2])
    assert child.get_tags()[1] == child.get_tags()[np.flatnonzero(child.numbers == 1)[0]]
    assert np.min(child.get_tags()) >= 10
    assert role_arrays(child)['is_buffer'].tolist() == [False,True,False,False]


def test_missing_invalid_and_legacy_roles():
    with pytest.raises(ValueError, match='requires'):
        evaluate_group_expression(Atoms('H'), 'not is_substrate')
    with pytest.raises(ValueError):
        set_roles(Atoms('H'), [False], [True])
    atoms = Atoms('CuH', tags=[0,1])
    migrated = migrate_legacy_tags(atoms)
    assert membership(migrated)['active'].tolist() == [False,True]
    assert migrated.get_tags().tolist() == [10,11]
    assert allocate_tags([0,1,10], 2).tolist() == [11,12]
    atoms.info['data'] = {'search_space': {'active': [False,True], 'buffer': [False,False]}}
    with pytest.raises(ValueError, match='Legacy'):
        SearchSpace().resolve(atoms)


def test_substrate_pairing_checks_buffer_and_nonperiodic_displacements():
    from gdpx.exploration.genetic_algorithm.generation import compare_two_atoms_by_substrates
    first = supported()
    second = first.copy()
    second.positions[1,0] += .1
    assert compare_two_atoms_by_substrates(first, second)
    second.positions[1,0] += 20
    assert not compare_two_atoms_by_substrates(first, second)
    second = first.copy()
    second.numbers[1] = 29
    assert not compare_two_atoms_by_substrates(first, second)


def test_contact_restraint_scope_and_fragment_internal_distances():
    from gdpx.sampling.restraints import normalise_restraints, validate_restraints
    atoms = Atoms('Cu3', positions=[[0,0,0],[.1,0,0],[3,0,0]], tags=[10,10,11])
    set_roles(atoms, [True,True,False], [False,True,False])
    rule = normalise_restraints([{'name':'close_atomic_contact'}])
    assert rule[0]['covalent_ratio'] == .6
    assert validate_restraints(atoms, rule, [2])
    assert not validate_restraints(atoms, rule, [1])
    rule = normalise_restraints([{'name':'close_atomic_contact', 'scope':'all'}])
    assert not validate_restraints(atoms, rule, [2])
    assert len(normalise_restraints()) == 2


@pytest.mark.parametrize('method', ['ga', 'bh'])
@pytest.mark.parametrize('scope,indices', [('active',[2,3]), ('buffer',[1]), ('active or buffer',[1,2,3])])
def test_buffer_moves_preserve_substrate_indices(method, scope, indices):
    atoms = supported()
    atoms.info['confid'] = 1
    before = atoms.positions.copy()
    if method == 'ga':
        from gdpx.exploration.genetic_algorithm.operators import instantiate_a_genetic_operator
        operator = instantiate_a_genetic_operator('mutation', dict(method='multi_move', fraction=1.,
            max_disp=.1, scope=scope, restraints=[]), dict(search_space=SearchSpace(), use_tags=True))
        child, _ = operator.get_new_individual([atoms])
        assert child is not None
    else:
        from gdpx.sampling import parse_operators
        operator = parse_operators([dict(method='multi_move', fraction=1., max_disp=.1,
                                        scope=scope, restraints=[])])[0][0]
        operator.search_space = SearchSpace()
        proposal = operator.propose(atoms, np.random.default_rng(3))
        assert proposal.valid
        child = atoms.copy()
        proposal.rollback()
        np.testing.assert_array_equal(atoms.positions, before)
    assert np.flatnonzero(np.any(child.positions != before, axis=1)).tolist() == indices
    np.testing.assert_array_equal(child.numbers, atoms.numbers)
    np.testing.assert_array_equal(child.arrays['is_substrate'], atoms.arrays['is_substrate'])


@pytest.mark.parametrize('method', ['ga','bh'])
def test_cross_group_fragments_are_skipped(method):
    atoms = supported()[:3]
    atoms.set_tags([10,11,11])
    atoms.info['confid'] = 1
    if method == 'ga':
        from gdpx.exploration.genetic_algorithm.operators import instantiate_a_genetic_operator
        op = instantiate_a_genetic_operator('mutation', dict(method='multi_move',fraction=1.,restraints=[]),
                                            dict(search_space=SearchSpace(),use_tags=True))
        assert op.get_new_individual([atoms])[0] is None
    else:
        from gdpx.sampling import parse_operators
        op = parse_operators([dict(method='multi_move',fraction=1.,restraints=[])])[0][0]
        op.search_space = SearchSpace()
        assert not op.propose(atoms,np.random.default_rng(4)).valid


def test_builder_preserves_mixed_fragment_substrate(tmp_path):
    from gdpx.structures.builders.random_structure import RandomStructureImprovedModifier
    support = supported()[:2]
    builder = RandomStructureImprovedModifier(composition={'Cu':1}, substrates=[support],
        region={'method':'sphere','origin':[8,8,8],'radius':1},
        covalent_ratio=[0,100], random_seed=42, directory=tmp_path/'builder')
    template = builder.build_templates()[0]
    frame = builder.run(size=1)[0]
    np.testing.assert_array_equal(frame.positions[:2], support.positions)
    np.testing.assert_array_equal(frame.numbers[:2], support.numbers)
    for key in ('is_substrate','is_buffer','tags'):
        np.testing.assert_array_equal(frame.arrays[key], template.arrays[key])
    assert frame.arrays['is_buffer'].tolist() == [False,True,False]


def test_rebuilding_does_not_change_roles_or_allocate_reserved_tags():
    from gdpx.structures.geometry.fragments import FragmentPolicy
    atoms = supported()
    before = role_arrays(atoms)
    FragmentPolicy().reconcile(atoms)
    assert np.all(atoms.get_tags() >= 10)
    for key in before:
        np.testing.assert_array_equal(atoms.arrays[key], before[key])


def test_buffer_is_not_eligible_for_population_fix_atoms():
    from gdpx.exploration.population.constraints import PopulationConstraints
    with pytest.raises(ValueError, match='only environ'):
        PopulationConstraints([dict(name='fix_atoms',group='buffer')], supported()[:2])


def test_ga_crossover_retains_substrate_and_order():
    from gdpx.exploration.genetic_algorithm.operators import instantiate_a_genetic_operator
    first = Atoms('Cu6', positions=[[0,0,0],[2,0,0],[4,4,4],[6,4,4],[4,6,4],[6,6,4]],
                  tags=np.arange(10,16), cell=[15]*3,pbc=True)
    set_roles(first,[True,True,False,False,False,False],[False,True,False,False,False,False])
    second = first.copy()
    second.positions[2:] += [0,0,.2]
    first.info['confid'],second.info['confid'] = 1,2
    op = instantiate_a_genetic_operator('crossover', dict(method='cut_and_splice',restraints=[]),
        dict(search_space=SearchSpace(),use_tags=True,slab=first[:2],blmin={(29,29):0.}))
    op.rng = np.random.default_rng(7)
    child, _ = op.get_new_individual([first,second])
    assert child is not None
    np.testing.assert_array_equal(child.positions[:2],first.positions[:2])
    np.testing.assert_array_equal(child.arrays['is_buffer'],first.arrays['is_buffer'])
    np.testing.assert_array_equal(child.numbers,first.numbers)


def test_bond_break_can_detach_active_part_of_cross_role_fragment():
    from gdpx.sampling import parse_operators
    atoms = Atoms('OHH',positions=[[5,5,5],[6,5,5],[5,6,5]],tags=[10]*3,cell=[20]*3,pbc=True)
    set_roles(atoms,[True,False,False])
    original=atoms.copy()
    op=parse_operators([dict(method='bond_break',particles=['H2O'],
        detach={'bond':['O','H'],'fragment':'H'},restraints=[])])[0][0]
    op.search_space=SearchSpace()
    proposal=op.propose(atoms,np.random.default_rng(3))
    assert proposal.valid
    np.testing.assert_array_equal(atoms.positions[0],original.positions[0])
    assert np.max(atoms.get_tags())>=11
    proposal.rollback()
    np.testing.assert_array_equal(atoms.positions,original.positions)
    np.testing.assert_array_equal(atoms.get_tags(),original.get_tags())


@pytest.mark.parametrize('atomic', [False, True])
def test_variable_composition_move_restores_roles_and_tags_on_rollback(atomic):
    from gdpx.sampling import parse_operators
    atoms = supported()
    original = atoms.copy()
    op = parse_operators([dict(method='exchange',particles=['H'],chempots=[0.],restraints=[])])[0][0]
    op.search_space = SearchSpace()
    op.use_fragments = not atomic
    op.bond_distance_dict = {(1,1):.62,(1,8):.97,(1,29):1.63,(8,8):1.32,(8,29):1.98,(29,29):2.64}
    op.custom_pair_distance_dict = None
    op.blmin = {pair: .1 for pair in op.bond_distance_dict}
    changed = False
    for seed in range(6):
        proposal = op.propose(atoms, np.random.default_rng(seed))
        if proposal.valid:
            changed |= len(atoms) != len(original)
            np.testing.assert_array_equal(atoms.numbers[:2], original.numbers[:2])
            assert atoms.arrays['is_substrate'][:2].all()
            assert not atoms.arrays['is_substrate'][2:].any()
            assert np.all(atoms.get_tags() >= 10)
            proposal.rollback()
        for key in original.arrays:
            np.testing.assert_array_equal(atoms.arrays[key], original.arrays[key])
    assert changed


def test_crossover_preserves_interleaved_fragment_atom_order():
    from gdpx.exploration.genetic_algorithm.crossover.periodic import PeriodicCutAndSpliceCrossover
    atoms = Atoms('ONHH', positions=[[2,2,2],[8,8,8],[3,2,2],[9,8,8]],
                  tags=[12,10,12,10],cell=[20]*3,pbc=False)
    op = PeriodicCutAndSpliceCrossover(slab=Atoms(),blmin={},use_tags=True,minfrac=0.,rng=np.random.default_rng(4))
    child = op._get_pairing(atoms,atoms.copy(),np.array([.25,.25,.25]),0,atoms.cell)
    assert child is not None
    np.testing.assert_allclose(child.positions,atoms.positions)
    np.testing.assert_array_equal(child.numbers,atoms.numbers)
    np.testing.assert_array_equal(child.get_tags(),atoms.get_tags())
