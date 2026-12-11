import abc
import copy
from typing import Any, Callable, Optional

import numpy as np
from ase import Atoms, data

from gdpx.structures.regions.factory import create_region


class BaseMCOperator(abc.ABC):
    #: Operator name.
    name: str = "abstract"

    #: Maximum attempts to generate the new position of a species.
    MAX_RANDOM_ATTEMPTS = 100

    #: Print function.
    _print: Callable = print

    #: Debug function.
    _debug: Callable = print

    def __init__(
        self,
        region: dict = {},
        group: Optional[str] = None,
        scope: Optional[str] = None,
        temperature: float = 300.0,
        pressure: float = 1.0,
        restraints=None,
        connectivity=None,
        use_rotation=True,
        max_random_attempts: int = 1000,
        probability: float = 1.0,
    ) -> None:
        """Initialise the modification operator.

        Args:
            temperature: Monte Carlo temperature [K].
            pressure: Monte Carlo pressure [bar].
            restraints: Proposal validity checks; geometric by default, [] disables.
            connectivity: Independent chemical bond settings for local graphs.

        """
        super().__init__()

        # Propability to be selected
        self.probability = probability

        # Check region
        region_params = copy.deepcopy(region)
        self.region = create_region(region_params)

        # Check group
        if scope is not None and (not isinstance(scope, str) or not scope.strip()):
            raise ValueError('scope must be a nonempty group expression.')
        if scope is not None and group is not None and scope != group:
            raise ValueError('scope conflicts with the legacy group alias.')
        self.group = scope if scope is not None else group

        # Check thermodynamic parameters
        self.temperature = temperature
        self.pressure = pressure

        from gdpx.sampling.restraints import normalise_restraints, normalise_connectivity
        self.restraints = normalise_restraints(restraints)
        self.connectivity = normalise_connectivity(connectivity)
        # Legacy geometry helpers are construction-only; validity is checked once
        # by the shared proposal restraint evaluator below.
        self.covalent_min, self.covalent_max = 0.8, 2.0
        self.allow_isolated = True
        self.skip_distance_check = True

        # Molecular rotation
        self.use_rotation = use_rotation

        # Maximum attempts for random operations
        self.MAX_RANDOM_ATTEMPTS = max_random_attempts

        # Some state information after mc attempts and before energy evaluation
        self._atoms = None
        self._state: dict[str, Any] = {}

        # Geometeric restraints which should be deprecated in the future
        self.blmin: Optional[dict[tuple[int, int], float]] = None

        # Indent before any print or string
        self._indent = ""

        return

    @property
    def acceptance(self):
        from gdpx.sampling.acceptance import acceptance_for
        return acceptance_for(self)

    def propose(self, atoms: Atoms, rng: np.random.Generator):
        """Borrow atoms for one transaction; configuration keeps no trial state."""
        from gdpx.sampling.proposal import MoveProposal
        search_space = getattr(self, "search_space", None)
        selected = search_space.select(atoms, self.group, movable=True) if search_space is not None else None
        original_tags = set(atoms.get_tags()) if search_space is not None else set()
        proposal = MoveProposal(atoms)
        if search_space is not None:
            proposal.set_info('data', copy.deepcopy(atoms.info.get('data', {})))
            from gdpx.structures.roles import substrate_mask
            support_indices = np.flatnonzero(substrate_mask(atoms))
            support_numbers = atoms.numbers[support_indices].copy()
            if 'exchange' in self.name and selected is not None:
                if any(substrate_mask(atoms)[selected]):
                    proposal.valid = False
                    proposal.diagnostic = 'Substrate insertion/deletion is unsupported'
                    proposal.rollback()
                    return proposal
        before_positions = atoms.positions.copy() if self.restraints else None
        before_numbers = atoms.numbers.copy() if self.restraints else None
        try:
            attempt = copy.copy(self)
            attempt.region = copy.copy(self.region)
            attempt._state = {}
            attempt._atoms = None
            attempt._transaction = proposal
            atomic_mode = selected is not None and not getattr(self, "use_fragments", True)
            if atomic_mode:
                # Geometry operators can reuse particle selection with one temporary
                # identity per atom; persistent chemical identities stay untouched.
                saved_tags = atoms.arrays.get("tags")
                if saved_tags is not None:
                    proposal.watch(np.arange(len(atoms)), names=('tags',))
                from gdpx.structures.tags import allocate_tags
                temporary = allocate_tags(atoms.get_tags(), len(atoms))
                tag_map = dict(zip(temporary, saved_tags)) if saved_tags is not None else {}
                atoms.arrays["tags"] = temporary
                try:
                    trial = attempt._propose(atoms, rng)
                finally:
                    if saved_tags is None:
                        atoms.arrays.pop("tags", None)
                    else:
                        atoms.arrays["tags"] = np.array([tag_map.get(tag, tag) for tag in atoms.get_tags()], dtype=int)
            else:
                trial = attempt._propose(atoms, rng)
            if trial is not None and self.restraints:
                from gdpx.sampling.restraints import validate_restraints
                if len(atoms) != len(before_positions):
                    changed = set(search_space.select(atoms, self.group)) if search_space is not None else set(np.flatnonzero(atoms.get_tags() > 0))
                    changed.update(range(len(before_positions), len(atoms)))
                else:
                    changed = np.flatnonzero(np.any(atoms.positions != before_positions, axis=1) | (atoms.numbers != before_numbers))
                if not validate_restraints(atoms, self.restraints, search_space.select(atoms, self.group) if search_space is not None else changed, use_fragments=not atomic_mode):
                    trial = None
                    attempt._extra_info = 'Restraint_Failed'
            if trial is not None and search_space is not None:
                from gdpx.structures.roles import persist_roles, substrate_mask
                # ASE appends False to boolean role arrays for newly inserted atoms.
                persist_roles(atoms)
                support_after = np.flatnonzero(substrate_mask(atoms))
                if not np.array_equal(support_indices, support_after) or not np.array_equal(atoms.numbers[support_after], support_numbers):
                    trial = None
                    attempt._extra_info = 'Substrate identity/order changed'
            proposal.diagnostic = getattr(attempt, "_extra_info", "-")
            if trial is None:
                proposal.valid = False
                proposal.rollback()
            else:
                if trial is not atoms:
                    raise RuntimeError("Moves must return their borrowed Atoms object.")
                # Acceptance context and portable reaction provenance escape
                # the short-lived attempt; no borrowed array references do.
                keys = (
                    "operation", "num_particles", "volume", "symm_factor",
                    "first_ptype", "second_ptype", "proposal_ratio", "bond_change",
                )
                proposal.metadata = {key: attempt._state[key] for key in keys if key in attempt._state}
                if self.name == "react":
                    proposal.metadata.update(direction=attempt._direction,
                                             particle_numbers=attempt._curr_particle_numbers,
                                             volume=attempt._curr_volume)
        except BaseException:
            if not proposal.closed:
                proposal.rollback()
            raise
        return proposal

    @property
    def state(self) -> dict:
        """Get the state of the operator."""
        return self._state

    @property
    def indent(self) -> str:
        """Get the indent string."""
        return self._indent

    @indent.setter
    def indent(self, indent: str) -> None:
        """Set the indent string."""
        self._indent = indent

        return

    def _check_region(self, atoms: Atoms) -> None:
        """Set _curr_tags_dict."""
        if self.region.__class__.__name__ == "AutoRegion":
            self.region._atoms = atoms

        tags_dict = self.region.get_tags_dict(atoms)
        content = "particles in system:  "
        content += "  " + "  ".join([str(k) + " " + str(len(v)) for k, v in tags_dict.items()])
        for x in content.split("\n"):
            self._print(self.indent + x)

        self._curr_tags_dict = self.region.get_contained_tags_dict(atoms, tags_dict)
        if hasattr(self, "search_space"):
            selected = set(self.search_space.select(atoms, self.group, movable=True))
            tags = atoms.get_tags()
            self._curr_tags_dict = {
                species: [tag for tag in values if set(np.flatnonzero(tags == tag)) <= selected]
                for species, values in self._curr_tags_dict.items()
            }
        content = "          in region:  "
        content += "  " + "  ".join([str(k) + " " + str(len(v)) for k, v in self._curr_tags_dict.items()])
        for x in content.split("\n"):
            self._print(self.indent + x)

        return

    def _select_species(
        self, atoms: Atoms, particles: Optional[list[str]] = None, rng=np.random.default_rng()
    ) -> list[int]:
        """"""
        # - pick a particle (atom/molecule)
        tags_within_region = []
        for k, v in self._curr_tags_dict.items():
            if particles is not None and k not in particles:
                continue
            tags_within_region.extend(v)
        self._print(self.indent + f"ntags of {particles}: {len(tags_within_region)}")

        if len(tags_within_region) > 0:
            picked_tag = rng.choice(tags_within_region)
            tags = atoms.get_tags()
            species_indices = [i for i, t in enumerate(tags) if t == picked_tag]
            self._print(
                self.indent + f"selected tag: {picked_tag} species: {atoms[species_indices].get_chemical_formula()}"
            )
        else:
            picked_tag = None
            species_indices = []

        return species_indices

    def _rotate_species(self, species: Atoms, rng=np.random):
        """"""
        species_ = species.copy()  # TODO: make clean atoms?
        org_com = np.mean(species_.positions, axis=0)
        if self.use_rotation and len(species_) > 1:
            phi, theta, psi = 360 * rng.uniform(0, 1, 3)
            species_.euler_rotate(phi=phi, theta=0.5 * theta, psi=psi, center=org_com)

        return species_

    def check_overlap_neighbour(self, nl, new_atoms: Atoms, cell, species_indices: list[int]) -> bool:
        """Check whether the species position is valid.

        This utility function should be deprecated in the future.

        Use neighbour list to check newly added atom is neither too close or too
        far from other atoms. The neighbour list is based on covalent_max distance.
        We have three status, `valid`, `invalid`, adn `isolated`.
        The situations being considered invalid:
            - Atomic distance too close (covalent_min).
            - All atoms in the species are isolated from the rest of the system.

        """
        assert self.blmin is not None, "BondLengthMinimumDict is not properly set."

        # Get species in the region
        num_atoms_in_species = len(species_indices)

        species_status = ["valid"] * num_atoms_in_species
        self._print(f"- {species_indices =}")

        # Get symbols here since some operators may change the symbol
        chemical_symbols = new_atoms.get_chemical_symbols()

        nl.update(new_atoms)
        for iatom, idx_pick in enumerate(species_indices):
            indices, offsets = nl.get_neighbors(idx_pick)
            self._debug(f"  check index {idx_pick} {new_atoms.positions[idx_pick]} nneighs: {len(indices)}")
            if len(indices) > 0:
                # check isolated species
                if all([(ni in species_indices) for ni in indices]):
                    species_status[iatom] = "isolated"
                    continue
                # check inter-species atomic distances
                for ni, offset in zip(indices, offsets):
                    # Check if the species contact other atoms in a reasonable distance.
                    # Intra-species distance will not be checked.
                    if ni not in species_indices:
                        dis = np.linalg.norm(
                            new_atoms.positions[idx_pick] - (new_atoms.positions[ni] + np.dot(offset, cell))
                        )
                        pairs = (
                            data.atomic_numbers[chemical_symbols[ni]],
                            data.atomic_numbers[chemical_symbols[idx_pick]],
                        )
                        if dis <= self.blmin[pairs]:
                            species_status[iatom] = "invalid"
                            self._debug(f"  distance: {ni} {dis} {self.blmin[pairs]}")
                            break
                    else:
                        ...
                else:
                    species_status[iatom] = "valid"
            else:
                # We need BREAK here?
                # For a single-atom species, one loop finishes.
                # For a multi-atom species, the code will not happen except when
                # the covalent_max is WAY TOO SMALL then ...
                # assert num_atoms_in_species == 1,
                species_status[iatom] = "isolated"
        self._print(f"  {species_status =}")

        status_ = []
        for s in species_status:
            if s == "valid" or s == "invalid":
                ...
            else:  # isolated
                if self.allow_isolated:
                    s = "valid"
                else:
                    s = "invalid"
            status_.append(s)

        return any([s == "invalid" for s in status_])

    @abc.abstractmethod
    def _propose(self, atoms: Atoms, rng=np.random.default_rng()) -> Optional[Atoms]:
        """Modify the input atoms.

        Returns:
            A new atoms is returned if the modification succeeds otherwise None is
            returned.

        """
        self._check_region(atoms)

        ...


    def as_dict(self) -> dict:
        """"""
        params = {}
        params["method"] = self.name
        params["region"] = self.region.as_dict()
        params["scope"] = self.group
        params["temperature"] = self.temperature
        params["pressure"] = self.pressure
        params["use_rotation"] = self.use_rotation
        params["restraints"] = copy.deepcopy(self.restraints)
        params["connectivity"] = copy.deepcopy(self.connectivity)
        params["probability"] = self.probability
        params["max_random_attempts"] = self.MAX_RANDOM_ATTEMPTS

        params = copy.deepcopy(params)

        return params
