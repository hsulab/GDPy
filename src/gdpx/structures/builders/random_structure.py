import copy
import time
from typing import Any, Optional

import joblib
import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

from gdpx.structures.geometry.composition import CompositionSpace
from gdpx.structures.geometry.insert import insert_fragments_by_step, prepare_fragments
from gdpx.structures.geometry.restraints import ParsedRestraint, parse_restraints
from gdpx.structures.geometry.spatial import get_bond_distance_dict
from gdpx.structures.regions.factory import create_region
from gdpx.structures.regions import LatticeRegion
from gdpx.utils.atoms_tags import (
    sort_structures_by_natoms_per_type,
    sort_structures_by_tags,
)

from .builder import StructureModifier

RANDOM_INTEGER_HIGH: int = 1_000_000_000_000


def stratified_random_structures(
    substrate: Atoms,
    composition_space,
    region,
    molecular_distances,
    covalent_ratio,
    bond_distance_dict,
    restraints: list[ParsedRestraint],
    outer_max_attempts: int,
    inner_max_attempts: int,
    n_jobs: int,
    rng: np.random.Generator,
) -> list[Atoms]:
    """"""
    # prepare inputs for parallel
    region.preprocess(substrate)
    prepared_substrates = [copy.deepcopy(substrate) for _ in range(outer_max_attempts)]
    prepared_fragments = [composition_space.get_fragments_from_one_composition(rng) for _ in range(outer_max_attempts)]
    prepared_random_states = rng.integers(low=0, high=RANDOM_INTEGER_HIGH, size=outer_max_attempts)

    backend = "loky"
    ret = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
        # joblib.delayed(insert_fragments_at_once)(
        joblib.delayed(insert_fragments_by_step)(
            substrate=substrate,
            fragments=fragments,
            region=region,
            molecular_distances=molecular_distances,
            covalent_ratio=covalent_ratio,
            bond_distance_dict=bond_distance_dict,
            restraints=restraints,
            random_state=random_state,
            max_attempts=inner_max_attempts,
        )
        for substrate, fragments, random_state in zip(prepared_substrates, prepared_fragments, prepared_random_states)
    )

    structures = [a for a in ret if a is not None]

    return structures


class RandomStructureImprovedModifier(StructureModifier):
    name: str = "random_structure_improved"

    def __init__(
        self,
        composition,
        region: Optional[dict[str, Any]] = None,
        box: Optional[np.ndarray] = None,
        pbc: bool = True,
        use_tags: bool = True,
        covalent_ratio=[0.8, 2.0],
        molecular_distances=[None, None],
        restraints: Optional[list[dict[str, Any]]] = None,
        max_times_size: int = 10,
        sort_by_tags: bool = True,
        sort_by_natoms_per_type: bool = True,
        type_list: Optional[list[str]] = None,
        *args,
        **kwargs,
    ):
        """"""
        super().__init__(*args, **kwargs)

        # Save init params
        self._init_params: dict[str, Any] = dict(
            composition=composition,
            region=region,
            box=box,
            pbc=pbc,
            covalent_ratio=covalent_ratio,
            molecular_distances=molecular_distances,
            restraints=restraints,
            max_times_size=max_times_size,
            sort_by_tags=sort_by_tags,
            sort_by_natoms_per_type=sort_by_natoms_per_type,
            type_list=type_list,
            **kwargs,
        )

        # Overwrite substrates if it is a file path
        if self._input_substrates is not None:
            self._init_params["substrates"] = self._input_substrates

        # Additional types in the composition space
        self.type_list = type_list if type_list is not None else []

        # Check composition
        self._compspec = CompositionSpace(composition)

        # Check box
        try:
            if box is not None:
                box = np.array(box)
                if box.size == 3:
                    self.box = np.diag(box)
                else:  # assume it is (3,3)
                    self.box = np.reshape(box, (3, 3))
            else:
                self.box = None
        except:
            raise RuntimeError(f"box must be a (3,) or (3,3) array but `{box}` is given.")

        self.pbc = pbc

        from gdpx.structures.roles import mark_substrate
        from gdpx.structures.tags import ensure_fragment_tags
        if self.substrates is not None:
            self.substrates = [a.copy() for a in self.substrates]
            for support in self.substrates:
                mark_substrate(support)
                ensure_fragment_tags(support)

        # To compatible with GA engine
        self._substrate = None
        if self.substrates is not None:
            self._substrate = self.substrates[0]
        else:
            self._substrate = Atoms("", cell=self.box, pbc=self.pbc)

        self.use_tags = use_tags
        if not self.use_tags:
            raise Exception("`random_structure_improved` must have use_tags to be True.")

        # Check region
        if region is not None:
            self.region = create_region(region)
        else:
            # either region or box must be given
            if self.box is None:
                raise Exception(f"Either region or box must be given.")
            else:
                assert isinstance(self.box, np.ndarray)
                self.region = LatticeRegion(origin=[0, 0, 0], cell=self.box.tolist())

        # Spatial tolerance
        self.covalent_ratio = covalent_ratio
        self.restraints = parse_restraints(restraints, covalent_ratio=covalent_ratio)

        # Keep the serialised bounds and caller/default list unchanged.
        molecular_distances = list(molecular_distances)
        if molecular_distances[0] is None:
            molecular_distances[0] = -np.inf
        if molecular_distances[1] is None:
            molecular_distances[1] = np.inf
        self.molecular_distances = molecular_distances

        # Attempts
        self.max_times_size = max_times_size

        # Whether we should have a consistent tags
        self.sort_by_tags = sort_by_tags

        # Whether we should have structures order by natoms per elements
        self.sort_by_natoms_per_type = sort_by_natoms_per_type

        return

    def _infer_chemical_types_in_composition_space(self) -> list[str]:
        """"""
        chemical_symbols = self._compspec.get_chemical_symbols()
        if self.substrates is not None:
            for substrate in self.substrates:
                chemical_symbols.extend(substrate.get_chemical_symbols())
        chemical_symbols.extend(self.type_list)
        chemical_symbols = sorted(list(set(chemical_symbols)))

        return chemical_symbols

    def _infer_chemical_numbers_in_composition_space(self) -> list[int]:
        """Infer what chemical numbers may occur based on the composition space and the substrates.

        This is normally used to determine the covalent bond distances.
        """
        chemical_symbols = self._infer_chemical_types_in_composition_space()
        chemical_numbers = [atomic_numbers[s] for s in chemical_symbols]

        return chemical_numbers

    def get_bond_distance_dict(self, ratio: float = 1.0) -> dict:
        """"""
        chemical_numbers = self._infer_chemical_numbers_in_composition_space()
        bond_distance_dict = get_bond_distance_dict(chemical_numbers, ratio=ratio)

        return bond_distance_dict

    def run(
        self,
        substrates: Optional[list[Atoms]] = None,
        size: int = 1,
        *args,
        **kwargs,
    ) -> list[Atoms]:
        """"""
        super().run(substrates=substrates, *args, **kwargs)

        if self.substrates is not None:
            ...
        else:
            if self.box is None:
                raise RuntimeError(f"box must be set when substrates are not given.")
            self.substrates = [Atoms("", cell=self.box, pbc=self.pbc)]

        from gdpx.structures.roles import mark_substrate
        from gdpx.structures.tags import ensure_fragment_tags
        self.substrates = [a.copy() for a in self.substrates]
        for support in self.substrates:
            mark_substrate(support)
            ensure_fragment_tags(support)

        # Infer chemical species may occur in structures
        bond_distance_dict = self.get_bond_distance_dict()

        # Generate structures
        # PERF: For easy random tasks, use stratified parallel run.
        #       try small_times_size first and increase it if not
        #       enough structures are generated.
        frames = []
        for isub, substrate in enumerate(self.substrates):
            self._print(f"generating structures based on substrate-{isub:>04d}.")
            curr_frames = []
            for i in range(self.max_times_size):
                num_curr_frames = len(curr_frames)
                if num_curr_frames == size:
                    break
                max_attempts = self.njobs * 2 ** int(np.log(size - num_curr_frames))
                st = time.time()
                batch_frames = stratified_random_structures(
                    substrate,
                    composition_space=self._compspec,
                    region=self.region,
                    molecular_distances=self.molecular_distances,
                    covalent_ratio=self.covalent_ratio,
                    bond_distance_dict=bond_distance_dict,
                    restraints=self.restraints,
                    outer_max_attempts=max_attempts,
                    inner_max_attempts=100,
                    n_jobs=self.njobs,
                    rng=self.rng,
                )
                et = time.time()
                self._print(
                    f"stride-{i:>04d} generates {len(batch_frames)} structures with {max_attempts} attempts in {et - st:.2f} seconds."
                )
                for atoms in batch_frames:
                    curr_frames.append(atoms)
                    if len(curr_frames) == size:
                        self._print(f"stride-{i:>04d} has already obtained {size} structures.")
                        break
            num_curr_frames = len(curr_frames)
            if num_curr_frames != size:
                raise RuntimeError(f"Need {size} but only {num_curr_frames} are generated.")
            frames.extend(curr_frames)

        return self._sort_frames(frames)

    def build_templates(self, substrates=None) -> list[Atoms]:
        """Return output layouts for every substrate/composition, without random placement.

        Atomic numbers, tags, cell, PBC, and sorting match ``run()``. Positions
        are placeholders: these structures must not be evaluated or relaxed.
        This method does not modify inputs, builder state, or the RNG.
        """
        sources = self._canonicalise_substrates(substrates) if substrates is not None else self.substrates
        if sources is None:
            if self.box is None:
                raise RuntimeError("box must be set when substrates are not given.")
            sources = [Atoms(cell=self.box, pbc=self.pbc)]
        frames = []
        for substrate in sources:
            for fragments in self._compspec.iter_fragments():
                atoms = substrate.copy()
                from gdpx.structures.roles import mark_substrate
                from gdpx.structures.tags import ensure_fragment_tags
                mark_substrate(atoms)
                ensure_fragment_tags(atoms)
                for fragment in prepare_fragments(atoms, fragments):
                    atoms += fragment
                atoms.positions[:] = 0.0
                frames.append(atoms)
        return self._sort_frames(frames)

    def _sort_frames(self, frames):
        """Apply the same output ordering to real structures and templates."""
        if self.sort_by_natoms_per_type:
            chemical_types = self._infer_chemical_types_in_composition_space()
            chemical_types = sorted(set(chemical_types).union(
                symbol for atoms in frames for symbol in atoms.get_chemical_symbols()))
            frames = sort_structures_by_natoms_per_type(frames, chemical_types)

        if self.sort_by_tags:
            frames = sort_structures_by_tags(frames)

        return frames

    def as_dict(self) -> dict:
        """"""
        params = copy.deepcopy(self._init_params)

        # Make sure we have correct class name
        params["method"] = self.name

        return params
