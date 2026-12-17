import pytest
from ase import Atoms
from gdpx.providers import get_provider_manager
from gdpx.providers.mace.manager import MaceManager


@pytest.mark.parametrize("interface,precision,style", [
    ("default", "float32", "mace no_domain_decomposition"),
    ("symmetrix", "float64", "symmetrix/mace"),
    ("symmetrix", "float32", "symmetrix/mace/float32"),
])
def test_mace_interfaces(tmp_path, interface, precision, style):
    model = tmp_path / ("model.json" if interface == "symmetrix" else "model.pt")
    model.touch()
    runtime = get_provider_manager().resolve_runtime({
        "potential": {"provider": "mace", "backend": "lammps", "interface": interface, "parameters": {
            "model": str(model), "type_list": ["O", "H"],
            "precision": precision,
            "command": "/custom/lmp -k on g 1 -sf kk",
        }},
        "executor": {"provider": "lammps", "method": "spc"},
    })
    calc = runtime.materialization.calculator
    assert calc.pair_style == style
    assert calc.newton == "on"
    assert calc.atom_modify == "map yes"
    assert "interface" not in calc.parameters
    calc.type_list = ["O", "H"]
    calc.directory = str(tmp_path / "run")
    atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 1]], cell=[10]*3, pbc=True)
    calc.write_input(atoms)
    text = (tmp_path / "run/in.lammps").read_text()
    assert f"pair_style  {style}" in text
    assert f"pair_coeff  * * {model} O H" in text


@pytest.mark.parametrize("params,message", [
    ({"interface": "invalid"}, "Unknown interface"),
    ({"interface": "symmetrix", "precision": "float16"}, "precision must"),
    ({"interface": "symmetrix", "suffix": ".model"}, "exported JSON"),
    ({"interface": "symmetrix", "multiple": True}, "only supports one"),
])
def test_invalid_mace_lammps_inputs(tmp_path, params, message):
    params = params.copy()
    model = tmp_path / ("model" + params.pop("suffix", ".json"))
    model.touch()
    models = [str(model)] * (2 if params.pop("multiple", False) else 1)
    with pytest.raises(ValueError, match=message):
        MaceManager().register_calculator({"backend": "lammps", "model": models, **params})


def test_default_mace_interface_unchanged(tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    manager = MaceManager()
    manager.register_calculator({"backend": "lammps", "model": str(model)})
    assert manager.calc.pair_style == "mace no_domain_decomposition"
