import sys
import types

from ase.calculators.emt import EMT

from gdpx.providers.nequip.manager import NequipManager


def test_nequip_compiled_loader(tmp_path, monkeypatch):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return EMT()
    monkeypatch.setitem(sys.modules, "nequip.integrations.ase",
                        types.SimpleNamespace(NequIPCalculator=types.SimpleNamespace(from_compiled_model=load)))
    model = tmp_path / "model.pt2"
    model.touch()
    NequipManager().register_calculator(dict(model=str(model),
                                           type_list=["Cu"], device="cuda"))
    assert calls == [dict(compile_path=str(model), device="cuda",
                         chemical_species_to_atom_type_map={"Cu": "Cu"})]
