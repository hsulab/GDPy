import copy
import pytest
from gdpx.exploration.population.config import PopulationConfig
from gdpx.exploration.population.schema import normalise_population, serialise_population
from gdpx.exploration.population.search_units import pop_operator_search_unit


def config():
    return dict(search_space=dict(periodic=False, groups={'active':'not is_substrate'}, particles={'kind':'atom'}),
                search_size=dict(initial=dict(total_size=2,builder_allocations=[dict(builder='random',size=2)]),
                                 generation=dict(total_size=1), retained=2),
                builders={'random':dict(method='random_structure_improved')})


def test_population_hierarchy():
    source=config()
    original=copy.deepcopy(source)
    internal, modern=normalise_population(source)
    policy=PopulationConfig(source)
    assert modern and policy.modern_layout
    assert not policy.periodic and not policy.use_fragments
    assert policy.init_size==2 and policy.gen_size==1 and policy.retained_size==2
    internal['search_units']=policy.search_units
    internal['retained_size']=policy.retained_size
    public=serialise_population(internal,source['search_space'])
    assert PopulationConfig(public).search_units==policy.search_units
    assert source==original


def test_particle_override():
    assert not pop_operator_search_unit({'particle_kind':'atom'},True)
    with pytest.raises(ValueError, match='not both'):
        pop_operator_search_unit({'particle_kind':'atom','search_unit_kind':'atom'},True)


def test_mixed_hierarchy_rejected():
    source=config()
    source['periodic']=True
    with pytest.raises(ValueError,match='under search_space'):
        PopulationConfig(source)


def test_completion_builder_list():
    from gdpx.exploration.population.schema import completion_builders
    assert completion_builders([{'name':'random','proportion':3}, {'name':'seeds'}]) == [
        {'builder':'random','proportion':.75}, {'builder':'seeds','proportion':.25}]
    for value in [['random'], [], [{'name':'x','proportion':float('inf')}], [{'name':'x'},{'name':'x'}]]:
        with pytest.raises(ValueError): completion_builders(value)


def test_construction_cell_fallback_and_conflict(tmp_path):
    import numpy as np
    from ase import Atoms
    from ase.io import write
    from gdpx.exploration.population.construction import ConstructionSpace
    seed=Atoms('Cu', positions=[[1,2,3]])
    path=tmp_path/'substrate.xyz'
    write(path,seed)
    space=ConstructionSpace(dict(substrate=str(path),cell=[10,10,10],composition={'Ni':2}), True)
    assert np.allclose(space.substrate.cell.lengths(),10)
    np.testing.assert_array_equal(space.substrate.positions,seed.positions)
    builder=space.builder_config({'method':'random_structure_improved'})
    assert builder['composition']=={'Ni':2}
    assert len(builder['substrates'][0])==1
    seed.set_cell([11,10,10])
    with pytest.raises(ValueError,match='conflicts'):
        space.prepare_candidate(seed)
    with pytest.raises(ValueError,match='cannot inherit'):
        space.builder_config({'method':'random_bulk'})


def test_variable_bulk_cell_inheritance():
    from gdpx.exploration.population.construction import ConstructionSpace
    space=ConstructionSpace({'composition':{'Cu':4},'cell':{'volume':48.,'bounds':{'a':[3.,6.]}}},True)
    result=space.builder_config({'method':'random_bulk'})
    assert result['box']['volume']==48.
    assert result['composition']=={'Cu':4}
    with pytest.raises(ValueError,match='requires a fixed cell'):
        space.builder_config({'method':'random_structure_improved'})


def test_full_ga_population_roundtrip(tmp_path):
    from ase import Atoms
    from ase.io import write
    from gdpx.exploration.factory import create_exploration
    path=tmp_path/'seed.xyz'
    write(path,Atoms('Cu2',positions=[[1,1,1],[3.5,1,1]],cell=[10]*3,pbc=True,tags=[10,11]))
    definition=config()
    definition['search_space']=dict(periodic=True,cell=[10]*3,composition={'Cu':2})
    definition['builders']={'random':dict(method='direct',frames=str(path))}
    recipe=dict(method='global_optimisation',population=definition,strategy=dict(
        method='genetic_algorithm',convergence={'generation':1},
        operators={'mutation':{'method':'multi_move','particle_kind':'atom'}},
        completion={'builders':[{'name':'random'}]}))
    engine=create_exploration(recipe)[0]
    assert engine.generator.name=='search_space'
    assert engine.generation_manager.completion_builder_proportions[0]['proportion']==1.
    import yaml
    from pathlib import Path
    engine.register_runtime(yaml.safe_load((Path(__file__).resolve().parents[2]/"examples/global_optimisation/runtimes/emt.yaml").read_text()))
    saved=engine.as_dict()
    assert 'population' in saved and 'system' not in saved
    runtime=saved.pop("runtime")
    again=create_exploration(saved)[0]
    again.register_runtime(runtime)
    assert again.population_config.init_size==2


def test_builder_and_operator_restraint_inheritance(tmp_path):
    from ase import Atoms
    from ase.io import write
    from gdpx.exploration.factory import create_exploration
    path=tmp_path/'seed.xyz'
    write(path,Atoms('Cu2',positions=[[1,1,1],[1.1,1,1]],cell=[10]*3,pbc=True,tags=[10,11]))
    definition=config()
    definition['search_space']=dict(periodic=True,cell=[10]*3,composition={'Cu':2},restraints=[])
    definition['builders']={'random':dict(method='direct',frames=str(path))}
    recipe=dict(method='global_optimisation',population=definition,strategy=dict(
        method='basin_hopping',convergence={'generation':1},steps_per_chain=1,
        operators=[dict(method='multi_move'),dict(method='multi_move',restraints=[{'name':'geometric'}])]))
    engine=create_exploration(recipe)
    assert len(engine.builders['random'].run(size=1))==1
    assert engine.operators[0].restraints==[]
    assert engine.operators[1].restraints[0]['name']=='geometric'
    definition['search_space'].pop('restraints')
    definition['builders']['random']['restraints']=[]
    engine=create_exploration(recipe)
    assert engine.operators[0].restraints[0]['name']=='close_atomic_contact'
    assert len(engine.builders['random'].run(size=1))==1
    definition['builders']['random'].pop('restraints')
    engine=create_exploration(recipe)
    assert engine.builders['random'].run(size=1)==[]


def test_shared_contact_count_restraint():
    from ase import Atoms
    from gdpx.sampling.restraints import normalise_restraints,validate_restraints
    restraint=normalise_restraints([dict(name='contact_count',pair=['Cu','Cu'],max=0,
                                       distance={'min':0.,'max':1.5},scope='all_atoms')])
    atoms=Atoms('Cu2',positions=[[0,0,0],[1,0,0]],cell=[10]*3,tags=[10,11])
    assert not validate_restraints(atoms,restraint)


def test_complete_population_example_constructs_and_evaluates(tmp_path):
    import yaml
    from pathlib import Path
    from gdpx.exploration.factory import create_exploration
    root=Path(__file__).resolve().parents[2]
    recipe=yaml.safe_load((root/'examples/global_optimisation/genetic_algorithm/population.yaml').read_text())
    recipe['population']['search_size']['initial']['total_size']=2
    recipe['population']['search_size']['initial']['builder_allocations'][0]['size']=2
    engine=create_exploration(recipe)[0]
    engine.directory=tmp_path/'search'
    runtime=yaml.safe_load((root/'examples/global_optimisation/runtimes/emt.yaml').read_text())
    runtime['executor']['parameters']['stop']['steps']=2
    engine.register_runtime(runtime)
    frames=engine.population_config._prepare_initial_population(engine.builders)
    assert len(frames)==2
    assert all(frame.get_chemical_formula()=='Cu7Ni6' for frame in frames)
    engine.materialize_worker()
    engine.run()
