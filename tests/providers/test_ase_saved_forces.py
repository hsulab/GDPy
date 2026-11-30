import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read

from gdpx.providers.ase.driver import save_trajectory
from gdpx.providers.ase.path import convert_atoms


class TestSavedForces(unittest.TestCase):
    def test_saved_forces_preserve_calculator_results(self):
        for writer in ("trajectory", "path"):
            for fixed in (False, True):
                with self.subTest(writer=writer, fixed=fixed), tempfile.TemporaryDirectory() as tmp:
                    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
                    forces = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]])
                    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=forces.copy())
                    atoms.info.update(step=0, image=0)
                    if fixed:
                        atoms.set_constraint(FixAtoms(indices=[0]))
                    if writer == "trajectory":
                        path = Path(tmp) / "traj.xyz"
                        save_trajectory(atoms, path)
                        saved = read(path)
                    else:
                        saved = convert_atoms(atoms)
                    np.testing.assert_allclose(saved.get_forces(apply_constraint=False), forces)
                    np.testing.assert_allclose(atoms.calc.results["forces"], forces)
                    self.assertEqual(saved.get_potential_energy(), -1.0)
                    if fixed:
                        np.testing.assert_array_equal(atoms.get_forces()[0], 0)
                        np.testing.assert_array_equal(saved.get_forces()[0], 0)
                        np.testing.assert_array_equal(saved.constraints[0].get_indices(), [0])
                        self.assertIsNot(saved.constraints[0], atoms.constraints[0])


if __name__ == "__main__":
    unittest.main()
