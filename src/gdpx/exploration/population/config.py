"""Shared population settings and initial candidate construction."""
import copy
import inspect
from typing import Optional
from collections.abc import Mapping

import numpy as np
from ase import Atoms

from gdpx.structures.builders import REGISTER as BUILDER_REGISTER
from gdpx.structures.builders.factory import canonicalise_builder
from ..persist.thanos import dispatch_thanos


def clean_seed_structures(frames):
    """Create independently owned initial candidates without losing custom arrays."""
    cleaned = []
    for frame in frames:
        atoms = frame.copy()
        atoms.info = {}
        cleaned.append(atoms)
    return cleaned


class PopulationConfig:
    """Algorithm-independent population settings and initial construction."""

    MAX_ATTEMPTS_MULTIPLIER = 10
    _print = staticmethod(print)
    _debug = staticmethod(print)

    def __init__(self, params, rng=None):
        if not isinstance(params, Mapping):
            raise ValueError("system must be a mapping.")
        from .schema import normalise_population
        self.public_space = copy.deepcopy(params.get('search_space', {}))
        params, self.modern_layout = normalise_population(params)
        self.resolved_params = params
        for key in ("name", "substrate"):
            if key in params:
                replacement = ("remove it; crossover parent compatibility is automatic" if key == "name"
                               else "move it to strategy.substrate")
                raise ValueError(f"system.{key} is no longer supported; {replacement}.")
        generation = params.get("generation")
        if isinstance(generation, Mapping):
            moved = {"reproduction", "mutation", "completion"} & generation.keys()
            if moved:
                raise ValueError("Move GA population policies: " + ", ".join(
                    f"system.generation.{key} -> strategy.{key}" for key in sorted(moved)))
        if "database_fname" in params:
            raise ValueError("system.database_fname is no longer configurable; remove it.")
        replacements = {
            "initial_size": "initial.total_size",
            "generation_size": "generation.total_size",
            "population_size": "retained_size",
            "random_offspring_generator": "builders and initial.builder_allocations",
        }
        old = replacements.keys() & params.keys()
        if old:
            migration = ", ".join(f"{key} -> {replacements[key]}" for key in sorted(old))
            raise ValueError(f"Legacy system keys are not supported: {migration}.")
        obsolete = {"init", "gen", "pmut", "pmut_custom", "random_generator", "reproduction"} & params.keys()
        if obsolete:
            raise ValueError("Legacy GA system keys are not supported: " + ", ".join(sorted(obsolete)) +
                             "; use system.initial, system.generation.total_size, and strategy policies.")
        self.rng = np.random.default_rng() if rng is None else rng
        for section in ("initial", "generation"):
            if not isinstance(params.get(section), Mapping):
                raise ValueError(f"system.{section} must be a mapping.")
        old_initial = {"size", "seed_file", "sources", "fallback_builder"} & params["initial"].keys()
        if old_initial:
            raise ValueError("Legacy system.initial keys are not supported: " + ", ".join(sorted(old_initial)) +
                             "; use total_size and builder_allocations.")
        old_generation = {"reprod", "mutate", "max_random_try", "max_reprod_try", "size", "random"}
        old_generation &= params["generation"].keys()
        if old_generation:
            raise ValueError("Legacy system.generation keys are not supported: " +
                             ", ".join(sorted(old_generation)) +
                             "; use total_size and put production policies under strategy.")
        self.init_size = self._positive_integer(params["initial"].get("total_size"), "system.initial.total_size")
        self.gen_size = self._positive_integer(params["generation"].get("total_size"), "system.generation.total_size")
        self.retained_size = self._positive_integer(params.get("retained_size", self.gen_size), "system.retained_size")
        self.initial_builder_allocations = self._parse_builder_allocations(
            params["initial"].get("builder_allocations"), self.init_size
        )
        from .search_space import SearchSpace
        self.search_space = SearchSpace(params.get("search_space"))
        self.periodic = self._boolean_setting(params, "periodic", True)
        self._configure_search_units(params)
        from gdpx.sampling.restraints import normalise_restraints
        self.restraints = normalise_restraints(self.public_space.get('restraints') if self.modern_layout else None)
        self.builder_restraints = {}
        from .fitness import normalise_fitness
        self.fitness = normalise_fitness(params.get('fitness'))
        self.construction = None
        if self.modern_layout:
            from .construction import ConstructionSpace
            self.construction = ConstructionSpace(self.public_space, self.periodic)
        from .constraints import PopulationConstraints
        self.constraints = PopulationConstraints(self.public_space.get('constraints'),
            self.construction.substrate if self.construction is not None else None)
        self.search_space.population_constraints = self.constraints
        self.comparator_config = copy.deepcopy(params.get("comparator", {"method": "interatomic_distance"}))
        thanos = params.get("thanos")
        self.extinct_callbacks = None
        if thanos is not None:
            configs = [thanos] if isinstance(thanos, Mapping) else thanos
            self.extinct_callbacks = [dispatch_thanos(**copy.deepcopy(c)) for c in configs]
        self.use_extinct = self.extinct_callbacks is not None

    def _configure_search_units(self, params):
        from .search_units import normalise_search_units

        if "search_units" in params:
            legacy = {"fragments", "use_fragments", "preserve_fragments", "fragment_detection", "rebuild_tags"} & params.keys()
            if legacy:
                raise ValueError("Do not combine system.search_units with legacy settings: " + ", ".join(sorted(legacy)))
            self.search_units = normalise_search_units(params["search_units"])
            connectivity = self.search_units["connectivity"]
            self.use_fragments = self.search_units["kind"] == "molecule"
            self.preserve_fragments = self.use_fragments
            self.fragment_detection = dict(enabled=connectivity["rebuild"],
                bond_ratio=connectivity["bond_scale"],
                bond_cutoffs=copy.deepcopy(connectivity["bond_overrides"]))
            self.require_tags = connectivity["rebuild"]
        else:
            self._configure_fragments(params)
            self.search_units = normalise_search_units(dict(
                kind="molecule" if self.use_fragments else "atom",
                connectivity=dict(rebuild=self.fragment_detection["enabled"], bonds=dict(
                    scale=self.fragment_detection["bond_ratio"],
                    overrides=self.fragment_detection["bond_cutoffs"]))))

    def _configure_fragments(self, params):
        from gdpx.sampling.fragments import normalise_fragment_detection

        section = params.get("fragments", {})
        if not isinstance(section, Mapping):
            raise ValueError("system.fragments must be a mapping.")
        unknown = section.keys() - {"use_fragments", "rebuild", "bond_ratio", "bond_cutoffs"}
        if unknown:
            raise ValueError("Unknown system.fragments settings: " + ", ".join(sorted(unknown)))
        if "rebuild_tags" in params:
            raise ValueError("Replace system.rebuild_tags with system.search_units.connectivity.rebuild.")
        grouping = {key: self._boolean_setting(params, key, True)
                    for key in ("preserve_fragments", "use_fragments") if key in params}
        if "use_fragments" in section:
            value = section["use_fragments"]
            if not isinstance(value, bool):
                raise ValueError("system.fragments.use_fragments must be a boolean.")
            grouping["fragments.use_fragments"] = value
        if len(set(grouping.values())) > 1:
            raise ValueError("system.fragments.use_fragments conflicts with a legacy grouping alias.")
        self.use_fragments = next(iter(grouping.values()), True)
        self.preserve_fragments = self.use_fragments

        legacy = normalise_fragment_detection(params.get("fragment_detection"))
        detection = dict(legacy)
        if "rebuild" in section:
            if not isinstance(section["rebuild"], bool):
                raise ValueError("system.fragments.rebuild must be a boolean.")
            detection["enabled"] = section["rebuild"]
        detection.update({key: section[key] for key in ("bond_ratio", "bond_cutoffs") if key in section})
        self.fragment_detection = normalise_fragment_detection(detection)
        if "fragment_detection" in params and self.fragment_detection != legacy:
            raise ValueError("system.fragments conflicts with the legacy fragment_detection section.")
        self.fragments = dict(use_fragments=self.use_fragments,
                              rebuild=self.fragment_detection["enabled"],
                              bond_ratio=self.fragment_detection["bond_ratio"],
                              bond_cutoffs=copy.deepcopy(self.fragment_detection["bond_cutoffs"]))
        self.require_tags = self.fragments["rebuild"]

    def initialise_builders(self, params, streams):
        params = self.resolved_params
        configs = params.get("builders")
        if not isinstance(configs, Mapping) or not configs:
            raise ValueError("Global-optimisation system requires a non-empty 'builders' mapping.")
        if not all(isinstance(name, str) and name for name in configs):
            raise ValueError("Population builder names must be non-empty strings.")
        reference = params.get("reference_builder", "init" if "init" in configs or not self.modern_layout else next(iter(configs)))
        if not isinstance(reference, str) or reference not in configs:
            raise ValueError(
            "system.reference_builder must name one of system.builders; "
                "GDPy defaults reference_builder to 'init'."
            )
        self.reference_builder_name = reference
        self.builders = {}
        for name, config in configs.items():
            seed = streams.seed(f"builder/{name}")
            if isinstance(config, Mapping):
                config = copy.deepcopy(dict(config))
                if self.construction is not None:
                    config = self.construction.builder_config(config)
                    # One shared postconstruction evaluator owns validity checks.
                    local = config.pop('restraints', self.restraints)
                    if 'covalent_ratio' in config:
                        local = [dict(name='geometric', covalent_ratio=config.pop('covalent_ratio'))] + [item for item in local if item.get('name') != 'geometric']
                    from gdpx.sampling.restraints import normalise_restraints
                    self.builder_restraints[name] = normalise_restraints(local)
                    if config.get('method') in {'random_bulk', 'random_structure_improved', 'adsorbate_insertion'}:
                        # Reject unavoidable collisions during placement; isolation is checked on complete structures.
                        lower = max((r['covalent_ratio'][0] for r in self.builder_restraints[name] if r['name'] == 'geometric'), default=0.)
                        config['covalent_ratio'] = [lower, 1e6]
                        if config.get('method') == 'random_bulk':
                            config['test_too_far'] = False
                old = {"pbc", "use_tags"} & config.keys()
                if old:
                    raise ValueError(
                        f"System builder {name!r} contains system-owned keys: "
                        "pbc -> system.periodic, use_tags -> system.preserve_fragments."
                    )
                builder_class = BUILDER_REGISTER[config.get("method", "direct")]
                if "pbc" in inspect.signature(builder_class.__init__).parameters:
                    config["pbc"] = self.periodic
                config["random_seed"] = seed
                builder = canonicalise_builder(config)
            else:
                builder = config
                if not hasattr(builder, "set_rng"):
                    raise TypeError(f"Population builder {name!r} must be a builder configuration or instance.")
                builder.set_rng(seed)
            if builder is None:
                raise ValueError(f"Population builder {name!r} could not be initialised.")
            if hasattr(builder, "use_tags"):
                builder.use_tags = True
            builder.rng = streams.get(f"builder/{name}")
            self.builders[name] = builder
        if self.modern_layout:
            from .preflight import preflight_builders
            preflight_builders(self)
            for name, builder in self.builders.items():
                original_run = builder.run
                builder._population_source_run = original_run
                def run(*args, _run=original_run, _restraints=self.builder_restraints.get(name, self.restraints), **kwargs):
                    frames = _run(*args, **kwargs)
                    frames = [frames] if isinstance(frames, Atoms) else frames or []
                    output = [frame.copy() for frame in frames]
                    for frame in output:
                        self.construction.prepare_candidate(frame)
                        self.constraints.apply(frame, 'builder output')
                    from gdpx.sampling.restraints import validate_restraints
                    return [frame for frame in output if validate_restraints(
                        frame, _restraints, self.search_space.select(frame), use_fragments=self.use_fragments)]
                builder.run = run
        self._require_builders(self.builders, [a["builder"] for a in self.initial_builder_allocations])
        return self.builders

    def serialise(self, params):
        params = self.resolved_params if self.modern_layout else params
        result = {key: copy.deepcopy(value) for key, value in params.items() if key != "builders"}
        for key in ("fragments", "use_fragments", "preserve_fragments", "fragment_detection"):
            result.pop(key, None)
        result["search_units"] = copy.deepcopy(self.search_units)
        result["retained_size"] = self.retained_size
        result["comparator"] = copy.deepcopy(self.comparator_config)
        if 'fitness' in params:
            result['fitness'] = copy.deepcopy(self.fitness)
        result["builders"] = {}
        for name, builder in self.builders.items():
            config = copy.deepcopy(self.resolved_params['builders'][name]) if self.modern_layout and isinstance(self.resolved_params['builders'][name], Mapping) else copy.deepcopy(builder.as_dict())
            config.pop("pbc", None)
            config.pop("use_tags", None)
            result["builders"][name] = config
        if self.modern_layout:
            from .schema import serialise_population
            result = serialise_population(result, self.public_space)
        return result

    @staticmethod
    def _boolean_setting(params: Mapping, key: str, default: bool) -> bool:
        value = params.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"system.{key} must be a boolean; got {value!r}.")
        return value

    @staticmethod
    def _positive_integer(value, path: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{path} must be a positive integer; got {value!r}.")
        return value

    @staticmethod
    def _nonnegative_integer(value, path: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{path} must be a non-negative integer; got {value!r}.")
        return value

    def _parse_builder_allocations(self, allocations, total_size: int) -> list[dict]:
        if not isinstance(allocations, list) or not allocations:
            raise ValueError("system.initial.builder_allocations must be a non-empty list.")
        parsed = []
        names = set()
        for index, allocation in enumerate(allocations):
            if (
                not isinstance(allocation, Mapping)
                or not isinstance(allocation.get("builder"), str)
                or not allocation["builder"]
            ):
                raise ValueError(f"system.initial.builder_allocations[{index}] requires a builder name.")
            size = self._nonnegative_integer(allocation.get("size"), f"system.initial.builder_allocations[{index}].size")
            maximum_attempts = allocation.get("maximum_attempts", size * self.MAX_ATTEMPTS_MULTIPLIER)
            maximum_attempts = self._nonnegative_integer(
                maximum_attempts, f"system.initial.builder_allocations[{index}].maximum_attempts"
            )
            name = allocation["builder"]
            if name in names:
                raise ValueError(f"system.initial.builder_allocations repeats builder {name!r}.")
            names.add(name)
            parsed.append(dict(builder=name, size=size, maximum_attempts=maximum_attempts))
        if sum(x["size"] for x in parsed) != total_size:
            raise ValueError("system.initial builder allocation sizes must sum to system.initial.total_size.")
        return parsed

    def _generate_from_builder(self, name: str, builder, size: int, maximum_attempts: int) -> list[Atoms]:
        frames: list[Atoms] = []
        for _ in range(maximum_attempts):
            if len(frames) == size:
                break
            generated = builder.run(size=size - len(frames))
            if isinstance(generated, Atoms):
                generated = [generated]
            if generated is None:
                generated = []
            if not isinstance(generated, list) or not all(isinstance(atoms, Atoms) for atoms in generated):
                raise RuntimeError(f"Builder {name!r} returned invalid structures.")
            if len(generated) > size - len(frames):
                raise RuntimeError(f"Builder {name!r} returned more structures than requested.")
            generated = [atoms.copy() for atoms in generated]
            for offset, atoms in enumerate(generated):
                self.validate_candidate(atoms, f"builder {name!r}", len(frames) + offset, reset_search_space=True)
            frames.extend(generated)
        if len(frames) != size:
            raise RuntimeError(
                f"Builder {name!r} generated {len(frames)} of {size} requested structures "
                f"after {maximum_attempts} attempts."
            )
        return frames

    def validate_candidate(self, atoms: Atoms, source: str, index: Optional[int] = None, *, reset_search_space=False,
                           resolve_search_space=True, calculation_result=False) -> None:
        """Validate population-wide system invariants for a candidate."""
        location = source if index is None else f"{source} candidate {index}"
        expected_pbc = np.full(3, self.periodic, dtype=bool)
        if not np.array_equal(atoms.get_pbc(), expected_pbc):
            raise ValueError(
                f"{location} has periodic boundary conditions {atoms.get_pbc().tolist()}, "
                f"but system.periodic is {self.periodic}."
            )
        if self.require_tags and not atoms.has("tags"):
            raise ValueError(f"{location} requires explicit ASE tags for fragment rebuilding or population SA; "
                             "use 0 for substrate and positive tags for searched atoms or fragments.")
        if self.preserve_fragments and not atoms.has("tags"):
            raise ValueError(
                f"{location} has no explicit ASE tags, but system.preserve_fragments is true."
            )
        if self.preserve_fragments or self.require_tags:
            tags = atoms.get_tags()
            if np.any(tags < 0) or not np.any(tags > 0):
                raise ValueError(
                    f"{location} must use tag 0 only for substrate atoms and positive tags "
                    "for mobile fragments when explicit search tags are required."
                )

        if resolve_search_space:
            self.constraints.apply(atoms, location)
            self.search_space.resolve(atoms, reset=reset_search_space, check_runtime=not calculation_result)
        else:
            self.constraints.apply(atoms, location, template=True)

    @staticmethod
    def _require_builders(builders: Mapping, names) -> None:
        missing = sorted(set(names) - set(builders))
        if missing:
            raise ValueError(f"Unknown system builders: {', '.join(missing)}.")

    def _prepare_initial_population(self, builders: Mapping) -> list[Atoms]:
        """Build the initial population from explicit, strictly sized allocations."""
        self._require_builders(builders, (x["builder"] for x in self.initial_builder_allocations))
        starting_population = []
        for allocation in self.initial_builder_allocations:
            name = allocation["builder"]
            frames = self._generate_from_builder(
                name, builders[name], allocation["size"], allocation["maximum_attempts"]
            )
            starting_population.extend(self.clean_initial_structures(frames, name))
        if len(starting_population) != self.init_size:
            raise RuntimeError("Failed to generate the configured initial population.")
        return starting_population

    @staticmethod
    def clean_initial_structures(frames: list[Atoms], builder_name: str) -> list[Atoms]:
        """Remove calculators and attach persisted initial-builder metadata."""
        cleaned = clean_seed_structures(frames)
        for atoms in cleaned:
            atoms.info["data"] = {"builder": builder_name}
            atoms.info["key_value_pairs"] = dict(
                origin=f"InitialBuilder:{builder_name}", extinct=0
            )
        return cleaned
