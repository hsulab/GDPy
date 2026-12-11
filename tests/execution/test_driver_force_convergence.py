from types import SimpleNamespace
from tempfile import TemporaryDirectory

import unittest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from gdpx.execution.driver import BaseDriver


def _check(forces, task, *, constraint=None, fixed=None):
    atoms = Atoms("H" * len(forces))
    atoms.calc = SinglePointCalculator(atoms, forces=forces)
    atoms.info["step"] = 0
    if fixed is not None:
        atoms.set_constraint(FixAtoms(indices=fixed))
    setting = SimpleNamespace(
        task=task, steps=200, fmax=0.05,
        get_run_params=lambda: {"constraint": constraint},
    )
    with TemporaryDirectory() as directory:
        driver = SimpleNamespace(
            setting=setting, directory=directory,
            _debug=lambda *args: None, _print=lambda *args: None,
        )
        return bool(BaseDriver.read_convergence_from_trajectory(driver, [atoms]))


class TestPostRunForceConvergence(unittest.TestCase):
    def test_diagonal_force_above_threshold(self):
        for task in ("min", "cmin"):
            with self.subTest(task=task):
                self.assertFalse(_check([[0.04, 0.04, 0.0]], task))

    def test_all_atomic_norms_below_threshold(self):
        for task in ("min", "cmin"):
            with self.subTest(task=task):
                self.assertTrue(_check([[0.03, 0.03, 0.0], [0.02, 0.02, 0.02]], task))

    def test_negative_force_above_threshold(self):
        for task in ("min", "cmin"):
            with self.subTest(task=task):
                self.assertFalse(_check([[-0.06, 0.0, 0.0]], task))

    def test_constraints(self):
        for task in ("min", "cmin"):
            for constraint, fixed in (("index 0", None), (None, [0])):
                with self.subTest(task=task, constraint=constraint, fixed=fixed):
                    self.assertTrue(_check(
                        [[1.0, 1.0, 1.0], [0.03, 0.03, 0.0]], task,
                        constraint=constraint, fixed=fixed,
                    ))


if __name__ == "__main__":
    unittest.main()
