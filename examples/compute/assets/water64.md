# Periodic 64-water smoke-test structure

`water64.xyz` contains 64 H2O molecules (192 atoms), ordered O-H-H per
molecule, in a cubic 12.417191035572655 Angstrom cell with periodic boundary
conditions in all directions. The nominal density is 1.0 g/cm^3.

This is a constructed, **unequilibrated** structure for calculator/interface
smoke tests and comparisons. It is not an equilibrium liquid-water sample
or an accuracy reference. No reference energies, forces, or stresses are
included.

Construction used NumPy's default random generator with seed 1279:
oxygen centers on a 4 x 4 x 4 grid, each displaced independently by up to
0.06 Angstrom per Cartesian component; rigid water geometry with O-H
distance 0.9572 Angstrom and H-O-H angle 104.52 degrees; random rotations
from SciPy. Orientations were rejected when any intermolecular atom pair
was closer than 1.35 Angstrom under the minimum-image convention.
Coordinates were wrapped into the periodic cell.

The stored coordinates are the authoritative reusable fixture. The cell
volume was calculated using 18.01528 u per water molecule; density
recomputed with ASE's default masses may differ slightly from 1.0 g/cm^3.

First used for the NequIP-OAM-S v0.1 modern ASE smoke test on Della.
Load with:

```python
from ase.io import read

atoms = read("examples/compute/assets/water64.xyz")
```
