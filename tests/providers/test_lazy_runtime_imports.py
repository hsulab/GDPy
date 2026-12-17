import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gdpx.providers import optional


def test_optional_import_uses_python_module_cache():
    assert optional.import_optional("json", package="json", purpose="test") is sys.modules["json"]


@pytest.mark.parametrize("missing", ["example", "transitive"])
def test_optional_import_preserves_dependency_errors(monkeypatch, missing):
    error = ModuleNotFoundError("original failure", name=missing)

    def fail(name):
        raise error

    monkeypatch.setattr(optional, "import_module", fail)
    with pytest.raises(ModuleNotFoundError) as caught:
        optional.import_optional("example.runtime", package="example-kit", purpose="evaluate")
    assert caught.value.name == missing
    if missing == "example":
        assert "Install example-kit to evaluate" in str(caught.value)
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error


def test_registration_and_placeholders_do_not_import_runtimes():
    # A fresh interpreter catches eager imports even if another test loaded MACE.
    code = """
import importlib.abc
import sys
attempts = []
class RejectRuntimes(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mace', 'torch', 'deepmd', 'tensorflow', 'e3nn', 'nequip', 'allegro', 'fairchem', 'mattersim', 'graph_pes', 'prophet', 'tace'}:
            attempts.append(fullname)
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, RejectRuntimes())
from gdpx.providers.mace.manager import MaceManager
from gdpx.providers.deepmd.deepmd import DeepmdManager
from gdpx.providers.reann.reann import ReannManager
from gdpx.providers.nequip.manager import NequipManager
from gdpx.providers.fairchem.manager import FairChemManager
from gdpx.providers.allegro.manager import AllegroManager
from gdpx.providers.mattersim.manager import MatterSimManager
from gdpx.providers.prophet.manager import ProphetManager
from gdpx.providers.tace.manager import TaceManager
from gdpx.providers.deepmd.calculator import DP, BatchDP
from gdpx.providers.deepmd.calculator_v3 import DP as DP3
from gdpx.providers.ase.backend import DummyCalculator
for cls in (MaceManager, DeepmdManager, ReannManager, NequipManager, FairChemManager):
    manager = cls()
    manager.register_calculator({'backend': 'ase', 'type_list': ['H']})
    assert isinstance(manager.calc, DummyCalculator)
for cls in (AllegroManager, MatterSimManager, ProphetManager, TaceManager):
    assert isinstance(cls().calc, DummyCalculator)
for cls in (DP, DP3, BatchDP):
    assert cls('unused.model').dp is None
from gdpx.bootstrap import bootstrap_registries
bootstrap_registries()
assert not attempts, attempts
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=os.environ.copy(), timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mace_imports_at_model_creation(monkeypatch, tmp_path):
    from ase.calculators.calculator import Calculator
    from gdpx.providers.mace import manager as module

    calls = []
    class FakeMace(Calculator):
        def __init__(self, **kwargs):
            super().__init__()
            self.options = kwargs

    def load(name, **kwargs):
        calls.append(name)
        if name == "torch":
            return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        return SimpleNamespace(MACECalculator=FakeMace)

    monkeypatch.setattr(module, "import_optional", load)
    model = tmp_path / "model.model"
    model.write_bytes(b"fixture")
    manager = module.MaceManager()
    manager.register_calculator({"backend": "ase", "model": str(model), "precision": "float64"})
    assert calls == ["torch", "mace.calculators"]
    assert isinstance(manager.calc, FakeMace)
    assert manager.calc.options["default_dtype"] == "float64"


@pytest.mark.parametrize("module_name", ["calculator", "calculator_v3"])
def test_deepmd_imports_on_first_evaluation(monkeypatch, module_name):
    import importlib
    from ase import Atoms

    module = importlib.import_module("gdpx.providers.deepmd." + module_name)
    calls = []
    class FakeDP:
        def __init__(self, *args, **kwargs):
            pass
        def get_type_map(self):
            return ["H"]
        def get_ntypes(self):
            return 1
        def eval(self, **kwargs):
            return np.array([[1.0]]), np.zeros((1, 1, 3)), np.zeros((1, 9))
    def load(name, **kwargs):
        calls.append(name)
        return SimpleNamespace(DeepPotential=FakeDP, DeepPot=FakeDP)
    monkeypatch.setattr(module, "import_optional", load)
    calc = module.DP("unused.model")
    assert not calls
    calc.calculate(Atoms("H"), properties=["energy"])
    calc.calculate(Atoms("H"), properties=["energy"])
    assert len(calls) == 1
    assert calc.results["energy"] == 1.0

@pytest.mark.parametrize("provider,interface", [("nequip", "default"), ("nequip", "legacy"), ("fairchem", "default")])
def test_additional_torch_providers_load_only_with_model(monkeypatch, tmp_path, provider, interface):
    import importlib
    from ase.calculators.calculator import Calculator

    module = importlib.import_module(f"gdpx.providers.{provider}.manager")
    calls = []
    class FakeCalculator(Calculator):
        def __init__(self, *args, **kwargs):
            super().__init__()
        @classmethod
        def from_deployed_model(cls, **kwargs):
            return cls(**kwargs)
        @classmethod
        def from_compiled_model(cls, **kwargs):
            return cls(**kwargs)

    runtime = SimpleNamespace(
        NequIPCalculator=FakeCalculator,
        FAIRChemCalculator=FakeCalculator,
        pretrained_mlip=SimpleNamespace(get_predict_unit=lambda **kwargs: object()),
    )
    def load(name, **kwargs):
        calls.append(name)
        if name == "torch":
            return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        return runtime

    monkeypatch.setattr(module, "import_optional", load)
    # Isolate FairChem's existing cache-directory handling.
    monkeypatch.setenv("FAIRCHEM_CACHE_DIR", str(tmp_path))
    cls = module.NequipManager if provider == "nequip" else module.FairChemManager
    manager = cls()
    params = {"backend": "ase", "type_list": ["H"]}
    if provider == "nequip":
        params["interface"] = interface
    manager.register_calculator(params)
    assert not calls
    model = tmp_path / "model.pt"
    model.write_bytes(b"fixture")
    manager.register_calculator(dict(params, model=str(model)))
    expected = ["torch", "fairchem.core"]
    if provider == "nequip":
        expected = ["nequip.ase", "torch"] if interface == "legacy" else ["nequip.integrations.ase"]
    assert calls == expected
    assert isinstance(manager.calc, FakeCalculator)
