import sys
import types

import pytest

from ase.calculators.emt import EMT

from gdpx.providers.nequip.manager import NequipManager


@pytest.mark.parametrize("interface", [None, "default"])
def test_nequip_compiled_loader(tmp_path, monkeypatch, interface):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "nequip.integrations.ase",
                        types.SimpleNamespace(NequIPCalculator=types.SimpleNamespace(from_compiled_model=load)))
    model = tmp_path / "model.pt2"
    model.touch()
    params = dict(model=str(model), type_list=["Cu"], device="cuda")
    if interface is not None:
        params["interface"] = interface
    NequipManager().register_calculator(params)
    assert calls == [dict(compile_path=str(model), device="cuda",
                         chemical_species_to_atom_type_map={"Cu": "Cu"})]


@pytest.mark.parametrize("committee", [False, True])
def test_legacy_ase_loader(tmp_path, monkeypatch, committee):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "nequip.ase",
        types.SimpleNamespace(NequIPCalculator=types.SimpleNamespace(from_deployed_model=load)))
    monkeypatch.setitem(sys.modules, "nequip.integrations.ase", None)
    models = [tmp_path / "one.pth", tmp_path / "two.pth"]
    for model in models:
        model.touch()
    manager = NequipManager()
    manager.register_calculator(dict(
        interface="legacy", model=list(map(str, models)), type_list=["Cu"],
        device="cpu", species_to_type_name={"Cu": "copper"}, estimate_uncertainty=committee,
    ))
    assert calls == [dict(model_path=str(m), device="cpu", species_to_type_name={"Cu": "copper"})
                     for m in models[:2 if committee else 1]]
    assert manager.calc_params["interface"] == "legacy"


@pytest.mark.parametrize("interface,suffix", [
    ("default", ".nequip.pth"), ("default", ".nequip.pt2"), ("legacy", ".pth"),
])
@pytest.mark.parametrize("executor", ["ase", "lammps"])
def test_native_lammps_interfaces(tmp_path, interface, suffix, executor):
    from ase import Atoms
    from gdpx.providers import get_provider_manager
    model = tmp_path / ("model" + suffix)
    model.touch()
    runtime = get_provider_manager().resolve_runtime({
        "potential": {"provider": "nequip", "backend": "lammps", "parameters": {
            "interface": interface, "model": str(model), "type_list": ["Cu"],
            "command": "/custom/lmp-" + interface,
        }},
        "executor": {"provider": executor, "method": "spc"},
    })
    calc = runtime.materialization.calculator
    assert calc.pair_style == "nequip"
    assert calc.newton == "off"
    assert "interface" not in calc.parameters
    calc.type_list = ["Cu"]
    calc.directory = str(tmp_path / "run")
    calc.write_input(Atoms("Cu", positions=[[0,0,0]], cell=[10]*3, pbc=True))
    text = (tmp_path / "run/in.lammps").read_text()
    assert f"pair_coeff  * * {model} Cu" in text
    assert "newton  off" in text


def test_default_lammps_rejects_deployed_filename(tmp_path):
    model = tmp_path / "deployed.pth"
    model.touch()
    with pytest.raises(ValueError, match="interface: legacy"):
        NequipManager().register_calculator(dict(backend="lammps", model=str(model)))


@pytest.mark.parametrize("backend", ["ase", "lammps"])
def test_mace_does_not_accept_nequip_legacy_interface(backend):
    from gdpx.providers.mace.manager import MaceManager
    with pytest.raises(ValueError, match="Unknown interface"):
        MaceManager().register_calculator(dict(backend=backend, interface="legacy"))
