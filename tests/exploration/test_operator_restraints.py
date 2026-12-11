import copy
import numpy as np
import pytest
from ase import Atoms
from gdpx.sampling import parse_operators
from gdpx.sampling.restraints import normalise_restraints, validate_restraints
from gdpx.sampling.fragments import fragment_policy_for
from gdpx.execution.monte_carlo.monte_carlo import resolve_monte_carlo_system
from gdpx.exploration.genetic_algorithm.operators import instantiate_a_genetic_operator

GEO = [dict(name='geometric', covalent_ratio=[.8, 2.], allow_isolated=True)]


def test_explicit_restraints_and_collision_failure_roll_back():
    a = Atoms('HH', positions=[[0,0,0],[.1,0,0]], tags=[1,2], cell=[10]*3)
    for restraints, valid in [([],True),(GEO,False)]:
        op = parse_operators([dict(method='multi_move',particles=['H'],max_disp=1e-8,fraction=1.,restraints=restraints)])[0][0]
        # Move slightly so this is an affected-particle check.
        op.max_disp = 1e-8
        before = a.positions.copy()
        proposal = op.propose(a,np.random.default_rng(1))
        assert proposal.valid == valid
        if valid: proposal.rollback()
        np.testing.assert_array_equal(a.positions,before)
        assert parse_operators([op.as_dict()])[0][0].as_dict() == op.as_dict()


def test_isolation_is_external_to_particle_and_environ_is_checked():
    a=Atoms('HHO',positions=[[0,0,0],[.7,0,0],[8,0,0]],tags=[1,1,0],cell=[30]*3)
    restraint=normalise_restraints([dict(name='geometric',allow_isolated=False)])
    assert not validate_restraints(a,restraint,[0])
    a.positions[2]=[1.6,0,0]
    assert validate_restraints(a,restraint,[0])
    a.positions[2]=[.8,0,0]
    assert not validate_restraints(a,GEO,[0])


@pytest.mark.parametrize('value',[{},[{}],[dict(name='unknown')],[dict(name='geometric',skip_distance_check=True)]])
def test_invalid_restraint_schema(value):
    with pytest.raises(ValueError): normalise_restraints(value)


def test_standard_mc_rejects_restraints_biased_mc_allows_them():
    setup={'ensemble':{'method':'nvt','temperature':300}}
    ops=[dict(method='multi_move',restraints=GEO)]
    with pytest.raises(ValueError,match='empty restraints'):
        resolve_monte_carlo_system(setup,ops)
    resolve_monte_carlo_system(setup,ops,'biased_monte_carlo')
    resolve_monte_carlo_system(setup,[dict(method='multi_move',restraints=[])])


def test_connectivity_inheritance_and_pair_override_are_independent():
    config=dict(method='bond_break',particles=['H2O'],detach={'fragment':'H'},connectivity={'bond_overrides':{'H-O':1.1}},restraints=GEO)
    op=parse_operators([config],connectivity={'bond_scale':1.4,'bond_overrides':{'O-H':1.3,'H-H':.9},'rebuild':False})[0][0]
    assert op.fragment_policy.cutoff(('O','H')) == 1.1
    assert op.fragment_policy.cutoff(('H','H')) == .9
    assert op.connectivity['bond_scale']==1.4
    assert fragment_policy_for([op]) is None
    policy=fragment_policy_for([op],{'enabled':True,'bond_ratio':1.8})
    assert policy.bond_ratio==1.8


def test_graph_edges_do_not_depend_on_geometry_ratio():
    a=Atoms('OHH',positions=[[0,0,0],[.97,0,0],[0,.97,0]],tags=[1]*3,cell=[20]*3)
    config=dict(method='bond_break',particles=['H2O'],detach={'fragment':'H'},connectivity={'bond_overrides':{'O-H':.8}},restraints=[])
    op=parse_operators([config])[0][0]
    assert not op.propose(a,np.random.default_rng(1)).valid
    config['connectivity']['bond_overrides']['O-H']=1.1
    op=parse_operators([config])[0][0]
    assert op.propose(a,np.random.default_rng(1)).valid


@pytest.mark.parametrize('restraints,valid',[([],True),(GEO,False)])
def test_ga_has_no_implicit_builder_geometry_filter(restraints,valid):
    a=Atoms('Cu2',positions=[[0,0,0],[.1,0,0]],tags=[1,2],cell=[20]*3)
    a.info['confid']=1
    op=instantiate_a_genetic_operator('mutation',dict(method='multi_move',max_disp=1e-8,fraction=1.,restraints=restraints),dict(blmin={(29,29):100.}))
    child,_=op.get_new_individual([a])
    assert (child is not None)==valid


@pytest.mark.parametrize('key,value',[('covalent_ratio',[.8,2.]),('allow_isolated',True),('skip_distance_check',True)])
def test_removed_geometry_arguments(key,value):
    with pytest.raises(ValueError,match='restraints'):
        parse_operators([dict(method='multi_move',**{key:value})])


@pytest.mark.parametrize('method', ['cluster_rattle', 'cluster_rotation'])
def test_ga_local_graph_uses_connectivity_overrides(method):
    parent=Atoms('Cu2',positions=[[2,2,2],[5,2,2]],tags=[1,2],cell=[20]*3)
    parent.info['confid']=1
    for cutoff, count in [(3.2,1),(2.,2)]:
        op=instantiate_a_genetic_operator('mutation',dict(method=method,
            restraints=[],
            connectivity={'bond_overrides':{'Cu-Cu':cutoff}}),
            dict(bond_distance_dict={(29,29):2.64},connectivity={'bond_scale':1.2}))
        child, description=op.get_new_individual([parent])
        assert child is not None
        assert f'N{count}_' in description


def test_resumption_rejects_changed_rattle_restraints(tmp_path):
    from test_bond_change_bh import water, Worker
    from gdpx.exploration.basin_hopping.chain import run_hopping_rounds
    def execute(restraints):
        ops=parse_operators([dict(method='multi_move',particles=['H2O'],restraints=restraints)])[0]
        return run_hopping_rounds([water()],Worker(pending=True),ops,[1.],1,np.random.default_rng(9),tmp_path)
    execute([])
    with pytest.raises(ValueError,match='proposal restraints/connectivity'):
        execute(GEO)


def test_ga_restraints_check_selected_scope_against_environ():
    from gdpx.exploration.population.search_space import SearchSpace
    parent=Atoms('Cu3',positions=[[1,1,1],[12,1,1],[3.5,1,1]],tags=[1,0,0],cell=[30]*3)
    from gdpx.structures.tags import migrate_legacy_tags
    parent = migrate_legacy_tags(parent)
    parent.info['confid']=1
    policy=SearchSpace()
    op=instantiate_a_genetic_operator('mutation',dict(method='multi_move',max_disp=.001,fraction=1.,
        restraints=[dict(name='geometric',allow_isolated=False)]),
        dict(blmin={(29,29):100.},search_space=policy))
    child,_=op.get_new_individual([parent])
    assert child is not None  # Isolated environ atom is a reference, not a restrained particle.
    np.testing.assert_array_equal(child.positions[1:], parent.positions[1:])


@pytest.mark.parametrize('kind', ['bh', 'ga', 'biased_monte_carlo', 'monte_carlo'])
@pytest.mark.parametrize('explicit_empty', [False, True])
def test_method_restraint_defaults_and_empty_override(kind, explicit_empty):
    config = dict(method='multi_move', max_disp=1e-8, fraction=1.)
    if explicit_empty:
        config['restraints'] = []
    original = copy.deepcopy(config)
    if kind == 'ga':
        op = instantiate_a_genetic_operator('mutation', config, dict(blmin={(29, 29): 0.}))
    else:
        if kind != 'bh':
            configs, _ = resolve_monte_carlo_system(
                {'ensemble': {'method': 'nvt', 'temperature': 300}}, [config], kind)
        else:
            configs = [config]
        op = parse_operators(configs)[0][0]
    expected = [] if explicit_empty or kind == 'monte_carlo' else [
        dict(name='close_atomic_contact', covalent_ratio=.6, scope='inherit'),
        dict(name='geometric', covalent_ratio=[.8, 2.], allow_isolated=False, scope='inherit')]
    assert op.restraints == expected
    assert config == original
    atoms = Atoms('Cu2', positions=[[1, 1, 1], [1.1, 1, 1]], tags=[1, 2], cell=[20]*3)
    atoms.info['confid'] = 1
    if kind == 'ga':
        child, _ = op.get_new_individual([atoms])
        assert (child is not None) == (not expected)
    else:
        proposal = op.propose(atoms, np.random.default_rng(1))
        assert proposal.valid == (not expected)
        if proposal.valid:
            proposal.rollback()
