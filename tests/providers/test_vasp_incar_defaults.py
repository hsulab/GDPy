"""Regression coverage runnable with unittest in the NERSC gdp3 environment."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ase import Atoms
from ase.calculators.vasp import Vasp
from gdpx.providers.vasp.manager import VaspManager


class InteractiveStub(Vasp):
    def __init__(self, use_socket=False, **kwargs):
        super().__init__(**kwargs)


class TestVaspIncarDefaults(unittest.TestCase):
    def test_incar_precedes_defaults(self):
        cases = [
            ("GGA = RE\nLORBIT = 11\n", {}, "RE", 11),
            ("GGA = PS\n", {}, "PS", 10),
            ("ENCUT = 520\n", {}, "PE", 10),
            ("GGA = RE\n", {"gga": "PS", "lorbit": 12}, "PS", 12),
            ("GGA = RE\n", {"xc": "PBE"}, "PE", 10),
        ]
        for backend in ("vasp", "interactive"):
            for remote in (False, True):
                for template, overrides, gga, lorbit in cases:
                    with self.subTest(backend=backend, remote=remote, template=template,
                                      overrides=overrides):
                        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), patch.dict(
                            sys.modules, {"vasp_interactive": types.SimpleNamespace(VaspInteractive=InteractiveStub)}
                        ):
                            root = Path(directory)
                            incar = root / "template"
                            incar.write_text(template)
                            manager = VaspManager()
                            manager.register_calculator(dict(
                                backend=backend, remote=remote, incar=str(incar),
                                pp_path=directory, vdw_path=directory, **overrides))
                            calc = manager.calc
                            self.assertEqual(calc.string_params["gga"], gga)
                            self.assertEqual(calc.int_params["lorbit"], lorbit)
                            self.assertEqual(calc.input_params["pp"], "PBE")
                            atoms = Atoms("H", cell=[5, 5, 5], pbc=True)
                            with patch.object(calc, "_build_pp_list", return_value=[]):
                                calc.initialize(atoms)
                            calc.write_incar(atoms, directory=directory)
                            written = Vasp()
                            written.read_incar(root / "INCAR")
                            self.assertEqual(written.string_params["gga"], gga)
                            self.assertEqual(written.int_params["lorbit"], lorbit)


if __name__ == "__main__":
    unittest.main()
