import copy
import itertools
from typing import Any, Optional, Union

import ase
import ase.data
import numpy as np
from ase import Atoms

from gdpx.structures.geometry.composition import CompositionSpace
from gdpx.structures.geometry.ga import CellBounds, atoms_too_close, atoms_too_close_two_sets
from gdpx.structures.geometry.spatial import get_bond_distance_dict
from gdpx.utils.atoms_tags import sort_structures_by_natoms_per_type, sort_structures_by_tags

from .builder import StructureModifier


def get_random_cell_params(box_params: dict):
    """"""
    # Check number_of_variable_cell_vectors
    box_cell = np.array(box_params.get("cell", []))
    if box_cell.size not in [0, 3, 6, 9]:
        raise Exception("The cell must be an array with 0, 3, 6 or 9 entries.")
    box_cell = box_cell.reshape(-1, 3)
    box_cell_dim = box_cell.shape[0]

    number_of_variable_cell_vectors = 3 - box_cell_dim

    # Get box_to_place_in
    box_to_place_in = [[0.0, 0.0, 0.0], np.zeros((3, 3))]
    if box_cell_dim > 0:
        box_to_place_in[1][number_of_variable_cell_vectors:, :] = box_cell

    if number_of_variable_cell_vectors > 0:
        # Get cell_bounds
        box_bounds = box_params.get("bounds", {})
        if isinstance(box_bounds, dict):
            cell_bounds = {}
            angles = ["phi", "chi", "psi"]
            for k in angles:
                cell_bounds[k] = box_bounds.get(k, [15, 165])
            lengths = ["a", "b", "c"]
            for k in lengths:
                cell_bounds[k] = box_bounds.get(k, [2, 60])
            cell_bounds = CellBounds(cell_bounds)
        else:
            cell_bounds = box_bounds
        assert isinstance(cell_bounds, CellBounds), f"{cell_bounds} is not a CellBounds."

        # Get cell_splits
        box_splits = box_params.get("splits", None)
        if box_splits is not None:
            splits_ = {}
            for r, p in zip(box_splits["repeats"], box_splits["probs"]):
                splits_[tuple(r)] = p
            cell_splits = splits_
        else:
            cell_splits = None

        # Get cell_volume
        cell_volume = box_params.get("volume", None)
    else:
        cell_bounds = CellBounds()
        cell_splits = None
        cell_volume = None

    return (
        number_of_variable_cell_vectors,
        box_to_place_in,
        cell_bounds,
        cell_splits,
        cell_volume,
    )


class RandomBulkCandidateGenerator:
    """Place atoms in a periodic cell without relying on ``ase.ga``."""

    def __init__(
        self,
        composition,
        minimum_distances,
        number_of_variable_cell_vectors,
        box_to_place_in,
        cell_bounds,
        cell_volume,
        test_too_far,
        rng,
    ):
        self.numbers = [
            ase.data.atomic_numbers[symbol]
            for symbol, amount in composition
            for _ in range(amount)
        ]
        self.minimum_distances = minimum_distances
        self.number_of_variable_cell_vectors = number_of_variable_cell_vectors
        self.box_to_place_in = box_to_place_in
        self.cell_bounds = cell_bounds
        self.cell_volume = cell_volume
        self.test_too_far = test_too_far
        self.rng = rng

    def _make_cell(self):
        if self.number_of_variable_cell_vectors == 0:
            return np.asarray(self.box_to_place_in[1], dtype=float).copy()
        target_length = self.cell_volume ** (1.0 / 3.0)
        fixed = np.asarray(self.box_to_place_in[1], dtype=float)
        for _ in range(1000):
            lengths = target_length * np.exp(self.rng.normal(0.0, 0.15, size=3))
            lengths *= (self.cell_volume / np.prod(lengths)) ** (1.0 / 3.0)
            shear = self.rng.uniform(-0.15, 0.15, size=3)
            cell = np.array(
                [[lengths[0], 0.0, 0.0], [shear[0] * lengths[1], lengths[1], 0.0],
                 [shear[1] * lengths[2], shear[2] * lengths[2], lengths[2]]]
            )
            nvar = self.number_of_variable_cell_vectors
            if nvar < 3:
                cell[nvar:] = fixed[nvar:]
            determinant = abs(np.linalg.det(cell))
            if determinant > 1e-12 and self.cell_bounds.is_within_bounds(cell):
                return cell
        return None

    def get_new_candidate(self, maxiter=100):
        for _ in range(maxiter):
            cell = self._make_cell()
            if cell is None:
                continue
            scaled = self.rng.random((len(self.numbers), 3))
            atoms = Atoms(numbers=self.numbers, scaled_positions=scaled, cell=cell, pbc=True)
            from gdpx.structures.tags import allocate_tags
            atoms.set_tags(allocate_tags(count=len(atoms)))
            if atoms_too_close(atoms, self.minimum_distances):
                continue
            if self.test_too_far and len(atoms) > 1:
                maximum_distances = {
                    pair: 2.0 * distance for pair, distance in self.minimum_distances.items()
                }
                disconnected = any(
                    not atoms_too_close_two_sets(
                        atoms[[index]],
                        atoms[np.arange(len(atoms)) != index],
                        maximum_distances,
                    )
                    for index in range(len(atoms))
                )
                if disconnected:
                    continue
            return atoms
        return None


def get_a_bulk_generator(
    composition: tuple[tuple[str, int]],
    min_bond_distance_dict,
    number_of_variable_cell_vectors: int,
    box_to_place_in,
    cell_bounds: Optional[CellBounds] = None,
    cell_splits: Optional[dict] = None,
    cell_volume: Optional[float] = None,
    atomic_radius_ratio: float = 1.0,
    test_too_far: bool = True,
    rng=None,
) -> RandomBulkCandidateGenerator:
    """"""
    composition_chemical_numbers = [
        ase.data.atomic_numbers[s] for s in itertools.chain(*[[s] * n for s, n in composition])
    ]

    if number_of_variable_cell_vectors == 0:
        # Get the substrate and get random structures in a fixed box
        # similar to the ranomd_structure_improved
        ...
    else:
        # Get the substrate
        ...

        # Get the cell volume
        radii = np.array([ase.data.covalent_radii[x] for x in composition_chemical_numbers])
        regular_volume = np.sum([4 / 3.0 * np.pi * r**3 for r in radii])
        if cell_volume is None:
            cell_volume = regular_volume * (atomic_radius_ratio**3)
        else:
            ...  # Give a warning if the volume is too small?

    generator = RandomBulkCandidateGenerator(
        composition=composition,
        minimum_distances=min_bond_distance_dict,
        number_of_variable_cell_vectors=number_of_variable_cell_vectors,
        box_to_place_in=box_to_place_in,
        cell_bounds=cell_bounds or CellBounds(),
        cell_volume=cell_volume,
        test_too_far=test_too_far,
        rng=np.random.default_rng() if rng is None else rng,
    )

    return generator


class RandomBulkBuilder(StructureModifier):
    name: str = "random_bulk"

    def __init__(
        self,
        composition: dict[str, int],
        region: Optional[dict] = None,
        box: Optional[Union[list, dict]] = None,
        pbc: bool = True,
        use_tags: bool = True,
        covalent_ratio=[0.8, 2.0],
        molecular_distances=[None, None],
        test_too_far: bool = True,
        test_dist_to_slab: bool = True,
        max_times_size: int = 10,
        sort_by_tags: bool = True,
        sort_by_natoms_per_type: bool = True,
        *args,
        **kwargs,
    ):
        """Generate random structures with an ASE built-in method.

        Args:
            max_times_size: Number of attempts to create a number of candidates.
                If 10 structures are to create, run will try 5*10=50 times.
            use_tags: Whether use tags to distinguish molecules.

        """
        super().__init__(*args, **kwargs)

        # Save init params
        _init_params: dict[str, Any] = dict(
            composition=composition,
            region=region,
            box=box,
            pbc=pbc,
            covalent_ratio=covalent_ratio,
            molecular_distances=molecular_distances,
            max_times_size=max_times_size,
            test_too_far=test_too_far,
            test_dist_to_slab=test_dist_to_slab,
            sort_by_tags=sort_by_tags,
            sort_by_natoms_per_type=sort_by_natoms_per_type,
            **kwargs,
        )
        self._init_params = copy.deepcopy(_init_params)

        # Overwrite substrates if it is a file path
        if self._input_substrates is not None:
            self._init_params["substrates"] = self._input_substrates

        # To compatible with GA engine,
        # and substrates are not allowed in random bulk.
        self._substrate = Atoms("", pbc=True)
        if self.substrates is not None:
            if len(self.substrates) != 0:
                raise Exception("The random_bulk does not support substrates.")

        # The built-in cut_and_splice will reinit tags from 0 if use_tags is false,
        # here, use_tags is set true no matter what type of system is explored to
        # retain tags information.
        self.use_tags = use_tags
        if not self.use_tags:
            raise Exception("`random_builder` must have use_tags to be True.")

        # Check composition
        self._compspec = CompositionSpace(composition)

        self.covalent_ratio = covalent_ratio
        self.covalent_min = covalent_ratio[0]
        self.covalent_max = covalent_ratio[1]

        self.blmin = self.get_bond_distance_dict(ratio=self.covalent_min)

        self.test_too_far = test_too_far
        self.test_dist_to_slab = test_dist_to_slab

        # Some box-related settings
        self.box = box

        # Genetic algorithm bulk crossover needs
        # number_of_variable_cell_vectors and cell_bounds
        box_params = self.box
        if isinstance(box_params, list):
            box_params = dict(cell=box_params)
        elif isinstance(box_params, dict):
            ...
        else:
            raise Exception(f"Invalid box `{box_params}` with type `{type(box_params)}`.")

        (
            self.number_of_variable_cell_vectors,
            self.box_to_place_in,
            self.cell_bounds,
            self.cell_splits,
            self.cell_volume,
        ) = get_random_cell_params(box_params)

        self.pbc = pbc
        if not self.pbc:
            raise Exception("The random_bulk does not support non-periodic boundary conditions (pbc=False).")

        # Create region
        self.region = region
        if self.region is not None:
            raise Exception("The random_bulk does not accept region.")

        # The number of attempts to generate structures
        self.max_times_size = max_times_size

        #: Number of attempts to create a random candidate.
        self.max_attempts_per_candidate: int = 100

        # Whether we should have a consistent tags
        self.sort_by_tags = sort_by_tags

        # Whether we should have structures order by natoms per elements
        self.sort_by_natoms_per_type = sort_by_natoms_per_type

        return

    def get_bond_distance_dict(self, ratio: float = 1.0) -> dict:
        """"""
        bond_distance_dict = get_bond_distance_dict(self._compspec.get_chemical_numbers(), ratio=ratio)

        return bond_distance_dict

    def run(
        self,
        substrates: Optional[list[Atoms]] = None,
        size: int = 1,
        *args,
        **kwargs,
    ) -> list[Atoms]:
        """Modify input structures.

        Args:
            substrates: Building blocks.
            numbers: Number of each block.

        Returns:
            A list of structures.

        """
        super().run(substrates=substrates, *args, **kwargs)

        if self.substrates is not None:
            raise Exception(f"The random_bulk does not support substrates `{self.substrates}`.")
        else:
            ...

        # Instantiate the ase generator
        possible_compositions = self._compspec._compositions

        bulk_generators = []
        for composition in possible_compositions:
            generator = get_a_bulk_generator(
                composition,
                min_bond_distance_dict=self.blmin,
                number_of_variable_cell_vectors=self.number_of_variable_cell_vectors,
                box_to_place_in=self.box_to_place_in,
                cell_bounds=self.cell_bounds,
                cell_splits=self.cell_splits,
                cell_volume=self.cell_volume,
                atomic_radius_ratio=self.covalent_max,
                test_too_far=self.test_too_far,
                rng=self.rng,
            )
            bulk_generators.append(generator)
        num_generators = len(bulk_generators)

        max_attempts = size * self.max_times_size
        selected_generator_indices = self.rng.choice(num_generators, size=max_attempts, replace=True)

        # Generate structures
        frames, num_frames, num_attempts = [], 0, 0
        for i in range(max_attempts):
            num_frames = len(frames)
            if num_frames < size:
                atoms = bulk_generators[selected_generator_indices[i]].get_new_candidate(
                    maxiter=self.max_attempts_per_candidate
                )
                if atoms is not None:
                    frames.append(atoms)
                    num_frames += 1
            else:
                num_attempts = i
                self._print(f"Succeeded to create {size} structures after {num_attempts} attempts.")
                break
        else:
            num_attempts = size * self.max_times_size
            self._print(
                f"Failed to create {size} structures after {num_attempts} attempts, only {num_frames} are created."
            )

        # Normalize builder-specific fragment labels to ordinary IDs >= 10.
        num_atoms_in_substrate = len(self._substrate)
        assert num_atoms_in_substrate == 0
        for atoms in frames:
            prev_tags = atoms.get_tags()
            from gdpx.structures.tags import allocate_tags
            unique = np.unique(prev_tags)
            remap = dict(zip(unique, allocate_tags(count=len(unique))))
            atoms.set_tags([remap[tag] for tag in prev_tags])
            from gdpx.structures.roles import set_roles
            set_roles(atoms, np.zeros(len(atoms), bool))

        # Sort atoms in each structure by tags
        if self.sort_by_natoms_per_type:
            chemical_types = self._compspec.get_chemical_symbols()
            frames = sort_structures_by_natoms_per_type(frames, chemical_types)

        if self.sort_by_tags:
            frames = sort_structures_by_tags(frames)

        return frames

    def _print_blmin(self, blmin):
        """"""
        elements = []
        for k in blmin.keys():
            elements.extend(k)
        elements = set(elements)
        # elements = [ase.data.chemical_symbols[e] for e in set(elements)]
        nelements = len(elements)

        index_map = {}
        for i, e in enumerate(elements):
            index_map[e] = i
        distance_map = np.zeros((nelements, nelements))
        for (i, j), dis in blmin.items():
            distance_map[index_map[i], index_map[j]] = dis

        symbols = [ase.data.chemical_symbols[e] for e in elements]

        content = "Bond Distance Minimum\n"
        content += "  covalent ratio: {}\n".format(self.covalent_min)
        content += "  " + " " * 4 + ("{:>6}  " * nelements).format(*symbols) + "\n"
        for i, s in enumerate(symbols):
            content += "  " + ("{:<4}" + "{:>8.4f}" * nelements + "\n").format(s, *list(distance_map[i]))
        content += "  note: too far tolerance is\n"
        content += "        2 times covalent bond distance\n"

        return content

    def __repr__(self):
        """"""
        content = ""
        content += f"----- {self.__class__.__name__} Parameters -----\n"
        content += f"random_seed: {self.random_seed}\n"

        if self.blmin is not None:
            content += self._print_blmin(self.blmin)
        else:
            content += "Bond Distance Minimum\n"
            content += "  covalent ratio: {}\n".format(self.covalent_min)

        return content

    def as_dict(self) -> dict:
        """"""
        params = copy.deepcopy(self._init_params)
        params["method"] = self.name

        return params


class RandomClusterBuilder(StructureModifier):
    name: str = "random_cluster"

    def __init__(self, *args, **kwargs):
        """"""
        super().__init__(*args, **kwargs)

        raise Exception("Use `random_structure_improved` instead.")


class RandomSurfaceBuilder(StructureModifier):
    name: str = "random_surface"

    def __init__(self, *args, **kwargs):
        """"""
        super().__init__(*args, **kwargs)

        raise Exception("Use `random_structure_improved` instead.")
