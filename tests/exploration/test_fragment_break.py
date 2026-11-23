import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from gdpx.sampling import parse_operators
from gdpx.exploration.population.search_space import SearchSpace


def op(**kwargs):
    settings = dict(method='bond_break', particles=['H2O'], detach={'fragment':'H'},
                    skip_distance_check=True)
    settings.update(kwargs)
    result = parse_operators([settings])[0][0]
    result.search_space = SearchSpace({'buffer': 'index 3'})
    return result


def water():
    return Atoms('OHHO', positions=[[5,5,5],[5.97,5,5],[5,5.97,5],[10,10,5]],
                 tags=[1,1,1,0],cell=[30]*3,pbc=True)


def test_shell_and_fixed_stationary_and_rollback():
    a=water();a.set_constraint(FixAtoms(indices=[0]))
    before=a.positions.copy();tags=a.get_tags()
    operator=op()
    proposal=operator.propose(a,np.random.default_rng(4))
    assert proposal.valid
    event=proposal.metadata['bond_change']
    assert len(event['moved_indices'])==1
    assert 1.5*.97 <= event['bond_distance'] <= 2*.97
    np.testing.assert_array_equal(a.positions[0],before[0])
    proposal.rollback()
    np.testing.assert_array_equal(a.positions,before)
    np.testing.assert_array_equal(a.get_tags(),tags)
    restored=parse_operators([operator.as_dict()])[0][0]
    assert restored.settings==operator.settings


def test_site_intersects_scope_and_does_not_move_acceptor():
    for scope,valid in [('active',False),('active or buffer',True)]:
        a=water();before=a.positions.copy()
        operator=op(scope=scope,attach={'method':'sites','group':'index 3'})
        proposal=operator.propose(a,np.random.default_rng(9))
        assert proposal.valid==valid
        np.testing.assert_array_equal(a.positions[3],before[3])
        if valid:
            assert proposal.metadata['bond_change']['attach_site']==3
            proposal.rollback()


def test_two_multiatom_products_move_rigidly():
    a=Atoms('HOOH',positions=[[4.1,5,5],[5,5,5],[6.4,5,5],[7.3,5,5]],
            tags=[1]*4,cell=[30]*3,pbc=True)
    operator=op(particles=['H2O2'],detach={'fragment':'HO','bond':['O','O']})
    operator.search_space=SearchSpace()
    before=a.positions.copy()
    proposal=operator.propose(a,np.random.default_rng(2))
    assert proposal.valid
    ids=proposal.metadata['bond_change']['moved_indices']
    assert len(ids)==2
    delta=a.positions[ids]-before[ids]
    np.testing.assert_allclose(delta[0],delta[1])
    proposal.rollback()
    np.testing.assert_array_equal(a.positions,before)


@pytest.mark.parametrize('settings', [dict(detach={'fragment':'H3'}),dict(detach={'fragment':'H','bond':['C','H']}),
    dict(attach={'method':'sites','group':'index 0'})])
def test_invalid_products_or_no_matching_bond(settings):
    if settings.get('detach', {}).get('fragment') == 'H3':
        with pytest.raises(ValueError): op(**settings)
    else:
        proposal=op(**settings).propose(water(),np.random.default_rng(1))
        assert not proposal.valid


def test_fixed_moving_fragments_and_environment_acceptors_are_skipped():
    a=water();a.set_constraint(FixAtoms(indices=[1,2]))
    before=a.positions.copy()
    assert not op().propose(a,np.random.default_rng(1)).valid
    np.testing.assert_array_equal(a.positions,before)
    operator=op(scope='not index 99',attach={'method':'sites','group':'index 3'})
    operator.search_space=SearchSpace()
    assert not operator.propose(water(),np.random.default_rng(1)).valid


def test_buffer_fragments_keep_membership_after_split():
    a=water()
    operator=op(scope='buffer')
    operator.search_space=SearchSpace({'active':'index 3','buffer':'index 0 1 2'})
    proposal=operator.propose(a,np.random.default_rng(4))
    assert proposal.valid
    assert a.arrays['gdpx_active'].tolist()==[False,False,False,True]
    proposal.rollback()


def test_scope_alias_conflict():
    with pytest.raises(ValueError,match='conflicts'):
        op(scope='active',group='buffer')


@pytest.mark.parametrize('scope,valid',[('active',False),('active or buffer',True)])
def test_bond_form_acceptor_respects_scope(scope,valid):
    a=Atoms('HO',positions=[[5,5,5],[7,5,5]],tags=[1,0],cell=[20]*3,pbc=True)
    operator=parse_operators([dict(method='bond_form',particles=['H'],
        scope=scope,attach={'group':'index 1'},skip_distance_check=True)])[0][0]
    operator.search_space=SearchSpace({'buffer':'index 1'})
    proposal=operator.propose(a,np.random.default_rng(1))
    assert proposal.valid==valid
    if valid: proposal.rollback()


def test_products_are_required_without_legacy_fallback():
    with pytest.raises(ValueError, match="detach.fragment is required"):
        parse_operators([dict(method="bond_break", particles=["H"])])


@pytest.mark.parametrize('fragment', ['OH', 'HO'])
def test_detach_infers_remainder_and_matches_equivalent_formulas(fragment):
    a = water()
    operator = op(particles=['H2O', 'H2O2'], detach={'fragment': fragment})
    proposal = operator.propose(a, np.random.default_rng(2))
    assert proposal.valid
    event = proposal.metadata['bond_change']
    assert len(event['moved_indices']) == 2
    assert event['products'] == ['H', 'HO']
    proposal.rollback()


@pytest.mark.parametrize('old', [dict(products=['HO', 'H']), dict(bond=['O', 'H']),
                                dict(acceptor={'method': 'shell'})])
def test_removed_break_arguments_raise_migration_error(old):
    with pytest.raises(TypeError, match='detach.fragment'):
        op(**old)


@pytest.mark.parametrize('detach', [{}, {'fragment': 'H2O'}, {'fragment': 'H', 'unknown': 1}])
def test_invalid_detach_settings(detach):
    with pytest.raises(ValueError, match='detach'):
        op(detach=detach)
