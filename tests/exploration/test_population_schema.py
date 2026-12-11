import copy
import pytest
from gdpx.exploration.population.config import PopulationConfig
from gdpx.exploration.population.schema import normalise_population, serialise_population
from gdpx.exploration.population.search_units import pop_operator_search_unit


def config():
    return dict(search_space=dict(periodic=False, groups={'active':'tag > 0'}, particles={'kind':'atom'}),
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
