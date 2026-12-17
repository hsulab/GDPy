"""Public interface selection is independent of calculator parameters."""

import copy
import sys
from types import SimpleNamespace

import pytest
from ase.calculators.emt import EMT

from gdpx.execution.fingerprint import payload_digest
from gdpx.providers import MaterializationError, RuntimeConfig, get_provider_manager


@pytest.mark.parametrize("provider,interface", [
    ("mace", "symmetrix"), ("nequip", "symmetrix"), ("nequip", "legacy"),
])
def test_interface_survives_runtime_roundtrip(provider, interface, tmp_path):
    suffix = ".json" if interface == "symmetrix" else ".pth"
    model = tmp_path / ("model" + suffix)
    model.touch()
    raw = {
        "potential": {"provider": provider, "backend": "lammps", "interface": interface,
                      "parameters": {"model": str(model), "type_list": ["H", "O"]}},
        "executor": {"provider": "lammps", "method": "spc"},
    }
    original = copy.deepcopy(raw)
    runtime = get_provider_manager().resolve_runtime(raw)
    assert raw == original
    assert runtime.potential.interface == interface
    assert "interface" not in runtime.potential.parameters
    saved = runtime.config.to_dict()
    assert saved["potential"]["interface"] == interface
    assert "interface" not in saved["potential"]["parameters"]
    restored = get_provider_manager().resolve_runtime(saved)
    assert restored.potential == runtime.potential
    assert restored.materialization.commands == runtime.materialization.commands
    assert payload_digest(restored.config.to_dict()) == payload_digest(saved)
    changed = copy.deepcopy(saved)
    changed["potential"]["interface"] = "default"
    assert payload_digest(changed) != payload_digest(saved)


@pytest.mark.parametrize("provider", ["mace", "nequip"])
def test_public_symmetrix_ase_routing(provider, tmp_path, monkeypatch):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "symmetrix", SimpleNamespace(Symmetrix=load))
    model = tmp_path / "model.json"
    model.touch()
    runtime = get_provider_manager().resolve_runtime({
        "potential": {"provider": provider, "backend": "ase", "interface": "symmetrix",
                      "parameters": {"model": str(model), "precision": "float64", "use_kokkos": False}},
        "executor": {"provider": "ase", "method": "spc"},
    })
    assert calls == [dict(model_file=str(model), dtype="float64", use_kokkos=False)]
    assert runtime.potential.interface == "symmetrix"


def test_public_legacy_ase_routing(tmp_path, monkeypatch):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "nequip.ase",
        SimpleNamespace(NequIPCalculator=SimpleNamespace(from_deployed_model=load)))
    model = tmp_path / "deployed.pth"
    model.touch()
    get_provider_manager().resolve_runtime({
        "potential": {"provider": "nequip", "interface": "legacy",
                      "parameters": {"model": str(model), "device": "cpu", "type_list": ["Cu"]}},
        "executor": {"provider": "ase", "method": "spc"},
    })
    assert calls == [dict(model_path=str(model), device="cpu", species_to_type_name={"Cu": "Cu"})]


@pytest.mark.parametrize("provider,interface", [("mace", "legacy"), ("nequip", "bad"), ("emt", "symmetrix")])
def test_unsupported_interface_fails_before_loading(provider, interface):
    with pytest.raises(MaterializationError, match="Unsupported interface"):
        get_provider_manager().resolve_runtime({
            "potential": {"provider": provider, "interface": interface},
            "executor": {"provider": "ase", "method": "spc"},
        })


@pytest.mark.parametrize("interface", ["", False, 12, []])
def test_interface_must_be_nonempty_string(interface):
    with pytest.raises(ValueError, match="interface must be a nonempty string"):
        RuntimeConfig.from_mapping({
            "potential": {"provider": "nequip", "interface": interface},
            "executor": {"provider": "ase", "method": "spc"},
        })


@pytest.mark.parametrize("provider", ["mace", "nequip"])
def test_interface_is_not_a_public_calculator_parameter(provider):
    with pytest.raises(ValueError, match="Unknown potential parameter"):
        RuntimeConfig.from_mapping({
            "potential": {"provider": provider, "parameters": {"interface": "symmetrix"}},
            "executor": {"provider": "ase", "method": "spc"},
        })


def test_omitted_interface_keeps_default_config_stable():
    config = RuntimeConfig.from_mapping({
        "potential": {"provider": "emt"},
        "executor": {"provider": "ase", "method": "spc"},
    })
    runtime = get_provider_manager().resolve_runtime(config)
    assert runtime.potential.interface is None
    assert "interface" not in runtime.config.to_dict()["potential"]


def test_prepared_job_retains_potential_interface(tmp_path):
    from ase import Atoms
    from gdpx.execution.lifecycle import create_runtime_workers, prepare_compute
    model = tmp_path / "model.json"
    model.touch()
    config = {
        "potential": {"provider": "nequip", "backend": "lammps", "interface": "symmetrix",
                      "parameters": {"model": str(model), "type_list": ["H", "O"]}},
        "executor": {"provider": "lammps", "method": "spc"},
    }
    atoms = Atoms("OH2", positions=[[0,0,0],[0,0,1],[1,0,0]], cell=[10]*3, pbc=True)
    directory = tmp_path / "plan"
    plan = prepare_compute(config, [atoms], directory)
    workers = create_runtime_workers(plan.config)
    assert workers[0].runtime.potential.interface == "symmetrix"
    assert workers[0].as_dict()["potential"]["interface"] == "symmetrix"
    assert prepare_compute(config, [atoms], directory).plan_id == plan.plan_id
