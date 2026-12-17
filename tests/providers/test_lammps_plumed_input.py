import numpy as np
import pytest
from ase import Atoms
from gdpx.providers import get_provider_manager
from gdpx.providers.lammps.execution.settings import LmpDriverSetting


@pytest.mark.parametrize('as_text', [False, True])
def test_configured_plumed_reaches_actual_driver_input(tmp_path, monkeypatch, as_text):
    model=tmp_path/'model.pb'
    model.write_bytes(b'input rendering fixture')
    lines=['UNITS LENGTH=A ENERGY=eV TIME=ps', 'd: DISTANCE ATOMS=1,2',
           'r: RESTRAINT ARG=d AT=2.0 KAPPA=2.0', 'PRINT ARG=d,r.bias STRIDE=1 FILE=COLVAR']
    runtime=get_provider_manager().resolve_runtime({
        'potential': {'provider':'deepmd','backend':'lammps','parameters':{'model':str(model),'type_list':['H']}},
        'executor': {'provider':'lammps','method':'md','parameters':{
            'setup':{'ensemble':{'method':'nvt','temperature':300},'plumed':'\n'.join(lines) if as_text else lines},
            'output':{'trajectory':{'period':2}},'stop':{'steps':10}}}})
    driver=runtime.executor
    driver.directory=tmp_path/'run'
    driver.directory.mkdir()
    driver.calc.directory=str(driver.directory)
    driver.calc.type_list=['H']
    def render(atoms, *args, **kwargs):
        driver.calc.write_input(atoms)
        driver.calc.results={'forces':np.zeros((len(atoms),3))}
    monkeypatch.setattr(driver.calc,'calculate',render)
    atoms=Atoms('H2',positions=[[1,1,1],[3,1,1]],cell=[10,10,10],pbc=True)
    driver._irun(atoms)
    plumed=(driver.directory/'plumed.inp').read_text()
    text=(driver.directory/'in.lammps').read_text()
    assert 'DISTANCE ATOMS=1,2' in plumed
    assert 'STRIDE=2' in plumed
    assert 'plumedfile plumed.inp' in text
    assert 'metad energy yes' in text
    assert text.index('plumedfile') < text.index('run ')


def test_plumed_rejects_unsupported_task():
    with pytest.raises(ValueError,match='only for LAMMPS MD'):
        LmpDriverSetting(task='min',plumed=['d: DISTANCE ATOMS=1,2'])
