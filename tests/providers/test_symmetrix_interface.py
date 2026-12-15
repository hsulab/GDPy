import copy
import sys
import types

import pytest
from ase.calculators.emt import EMT

from gdpx.providers.mace.manager import MaceManager
from gdpx.providers.nequip.manager import NequipManager


@pytest.mark.parametrize("manager_cls", [MaceManager, NequipManager])
@pytest.mark.parametrize("committee", [False, True])
def test_symmetrix_ase(manager_cls, committee, tmp_path, monkeypatch):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "symmetrix", types.SimpleNamespace(Symmetrix=load))
    models = [tmp_path / "one.json", tmp_path / "two.json"]
    for model in models:
        model.touch()
    params = dict(backend="ase", interface="symmetrix", model=list(map(str, models)),
                  type_list=["Cu"], precision="float64", use_kokkos=False,
                  estimate_uncertainty=committee)
    original = copy.deepcopy(params)
    manager = manager_cls()
    manager.register_calculator(params)
    assert params == original
    assert calls == [dict(model_file=str(m), dtype="float64", use_kokkos=False)
                     for m in models[:2 if committee else 1]]
    assert manager.calc_params["interface"] == "symmetrix"


@pytest.mark.parametrize("manager_cls", [MaceManager, NequipManager])
@pytest.mark.parametrize("backend", ["ase", "lammps"])
@pytest.mark.parametrize("extra,match", [
    ({"interface": "invalid"}, "Unknown interface"),
    ({"lammps_interface": "symmetrix"}, "has been removed"),
    ({"interface": "symmetrix", "precision": "float16"}, "precision must"),
])
def test_invalid_interfaces(manager_cls, backend, extra, match):
    with pytest.raises(ValueError, match=match):
        manager_cls().register_calculator(dict(backend=backend, **extra))


@pytest.mark.parametrize("precision,style", [
    ("float32", "symmetrix/nequip/float32"), ("float64", "symmetrix/nequip")])
def test_nequip_symmetrix_lammps(tmp_path, precision, style):
    from ase import Atoms
    model = tmp_path / "model.json"
    model.touch()
    manager = NequipManager()
    manager.register_calculator(dict(backend="lammps", interface="symmetrix",
                                    model=str(model), precision=precision))
    calc = manager.calc
    assert calc.pair_style == style
    assert calc.newton == "on"
    assert "interface" not in calc.parameters
    calc.type_list = ["O", "H"]
    calc.directory = str(tmp_path / "run")
    calc.write_input(Atoms("OH", positions=[[0,0,0],[0,0,1]], cell=[10]*3, pbc=True))
    text = (tmp_path / "run/in.lammps").read_text()
    assert f"pair_style  {style}" in text
    assert f"pair_coeff  * * {model} O H" in text


@pytest.mark.parametrize("manager_cls", [MaceManager, NequipManager])
@pytest.mark.parametrize("backend", ["ase", "lammps"])
def test_symmetrix_requires_json(manager_cls, backend, tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    with pytest.raises(ValueError, match="exported JSON"):
        manager_cls().register_calculator(dict(model=str(model), backend=backend, interface="symmetrix"))
