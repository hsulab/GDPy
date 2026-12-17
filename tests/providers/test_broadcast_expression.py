import copy
import pytest
from gdpx.providers.broadcast_expression import expand_broadcast_expression as expand
from gdpx.providers.configuration import expand_runtime_configs
from gdpx.execution.lifecycle.service import _normalise_config


def test_paired_grid_and_exact_irregular_values():
    assert expand('zip(distance=round(linspace(2.05,2.25,3),2), angle=[2.71,2.72,2.74])') == [
        {'distance':2.05,'angle':2.71},{'distance':2.15,'angle':2.72},{'distance':2.25,'angle':2.74}]
    assert expand('zip(distance=[4.08,4.17],angle=[2.88,2.89])') == [
        {'distance':4.08,'angle':2.88},{'distance':4.17,'angle':2.89}]
    assert expand('range(3)')==[0,1,2]
    assert expand('[-2.0,+3]')==[-2.,3]


@pytest.mark.parametrize('expression',[
    'zip(d=[1,2],a=[3])','zip(d=[1],d=[2])','zip(**{})',
    '__import__("os").system("echo bad")','[x for x in range(3)]',
    'linspace(0,1,10001)','range(0,5,0)','[True]','[1e999]',
    '[]','linspace(0,1,1.5)','round([1.0],9999)','range(10**100)',
])
def test_invalid_expressions_fail(expression):
    with pytest.raises(ValueError):expand(expression)


def test_expression_matches_explicit_template_broadcast(tmp_path):
    template=tmp_path/'plumed.dat';template.write_text('AT={{d}},{{a}}\n')
    cfg={'potential':{'provider':'emt'},'executor':{'provider':'lammps','method':'md',
         'parameters':{'setup':{'plumed':{'template':str(template),'parameters':{}}}},
         'broadcast':{'setup.plumed.parameters':'zip(d=[2.05,2.14],a=[2.71,2.72])'}}}
    explicit=copy.deepcopy(cfg)
    explicit['executor']['broadcast']['setup.plumed.parameters']=[{'d':2.05,'a':2.71},{'d':2.14,'a':2.72}]
    assert _normalise_config(cfg)==_normalise_config(explicit)
    assert len(expand_runtime_configs(cfg))==2


def test_numeric_group_expressions():
    assert expand('2.05:2.25:0.10 4.17') == [2.05,2.15,2.25,4.17]
    assert expand('2.25:2.05:-0.10') == [2.25,2.15,2.05]
    assert expand('2.05 2.14 2.24') == [2.05,2.14,2.24]
    assert expand('1e-3 2e-3') == [.001,.002]
    for text in ['1:2:0','1:2:-1','1:2','1:99999:1']:
        with pytest.raises(ValueError):expand(text)


@pytest.mark.parametrize('mode,count', [('zip',2),('product',4)])
def test_explicit_mapping_modes(tmp_path,mode,count):
    p=tmp_path/'plumed.dat';p.write_text('AT={{d}},{{a}}\n')
    cfg={'potential':{'provider':'emt'},'executor':{'provider':'lammps','method':'md',
         'parameters':{'setup':{'plumed':{'template':str(p),'parameters':{}}}},
         'broadcast':{'mode':mode,'parameters':{
             'setup.plumed.parameters.d':'2.05 2.14',
             'setup.plumed.parameters.a':[2.71,2.72]}}}}
    result=_normalise_config(cfg)
    assert len(result)==count
    texts=[r['executor']['parameters']['setup']['plumed'][0] for r in result]
    if mode=='zip':assert texts==['AT=2.05,2.71\n','AT=2.14,2.72\n']
    else:assert texts==['AT=2.05,2.71\n','AT=2.05,2.72\n','AT=2.14,2.71\n','AT=2.14,2.72\n']
    cfg['executor']['broadcast']['parameters']['setup.plumed.parameters.a']=[2.71]
    if mode=='zip':
        with pytest.raises(ValueError,match='equal lengths'):_normalise_config(cfg)
    else:assert len(_normalise_config(cfg))==2
