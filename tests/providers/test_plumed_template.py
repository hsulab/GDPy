import copy
import pytest
import yaml
from ase import Atoms
from gdpx.providers.plumed_template import render_plumed_template
from gdpx.providers.configuration import expand_runtime_configs
from gdpx.utils.parser import parse_input_file
from gdpx.execution.lifecycle.service import _normalise_config


def config(path):
    return {'potential':{'provider':'emt'},'executor':{'provider':'lammps','method':'md',
        'parameters':{'setup':{'plumed':{'template':str(path),'parameters':{}}}},
        'broadcast':{'setup.plumed.parameters':[{'d':2.05,'a':2.71},{'d':2.14,'a':2.72}]}},
        'dispatch':{'pairing':'pairwise','batch_size':4}}


def test_template_broadcast_frozen_and_relative_paths(tmp_path, monkeypatch):
    template=tmp_path/'plumed.dat'
    template.write_text('r: RESTRAINT ARG=d,a AT={{ d }},{{a}} KAPPA=1,1\n')
    source=tmp_path/'md.yaml';source.write_text(yaml.safe_dump(config('plumed.dat')))
    monkeypatch.chdir(tmp_path.parent)
    raw=parse_input_file(source); original=copy.deepcopy(raw)
    configs=expand_runtime_configs(raw)
    assert raw==original
    assert len(configs)==2
    lines=[c.to_dict()['executor']['parameters']['setup']['plumed'] for c in configs]
    assert lines==[['r: RESTRAINT ARG=d,a AT=2.05,2.71 KAPPA=1,1\n'],
                   ['r: RESTRAINT ARG=d,a AT=2.14,2.72 KAPPA=1,1\n']]
    frozen=_normalise_config(raw)
    template.unlink()
    assert _normalise_config(frozen)==frozen


@pytest.mark.parametrize('text,params',[
    ('{{d}}',{}),('{{d}}',{'d':1,'typo':2}),('{{bad-name}}',{}),
    ('{{d}}',{'d':float('nan')}),('{{d}}',{'d':True}),
    ('{{d}}',{'d':'1\nRESTART'}),('{{d}}',{'d':'{{other}}'}),
])
def test_invalid_template_values_fail(tmp_path,text,params):
    path=tmp_path/'plumed.dat';path.write_text(text)
    with pytest.raises(ValueError):
        render_plumed_template({'template':path,'parameters':params})


def test_native_plumed_dollar_syntax_is_preserved(tmp_path):
    path=tmp_path/'plumed.dat';path.write_text('PRINT ARG=${name} FILE={{file}}\n')
    assert render_plumed_template({'template':path,'parameters':{'file':'COLVAR'}})==['PRINT ARG=${name} FILE=COLVAR\n']
