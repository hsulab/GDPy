"""Shared construction and configuration of population-based searches."""
import copy
from collections.abc import Mapping

from ..exploration import BaseExploration
from .config import PopulationConfig
from .population import Population
from .comparators import create_population_comparator
from .random import RandomStreamRegistry


SHARED_STRATEGY_SETTINGS = ("objective", "convergence", "use_archive")


def validate_strategy(strategy, method=None):
    if not isinstance(strategy, Mapping):
        raise ValueError("global_optimisation requires a strategy mapping with strategy.method.")
    selected = strategy.get("method")
    allowed = {
        "genetic_algorithm": {"operators", "reproduction", "mutation", "completion", "substrate"},
        "basin_hopping": {"operators", "steps_per_chain", "selection"},
        "simulated_annealing": {"temperatures", "selection", "simulation"},
    }
    if not isinstance(selected, str) or selected not in allowed:
        raise ValueError("strategy.method must be genetic_algorithm, basin_hopping, or simulated_annealing.")
    if method is not None and selected != method:
        raise ValueError(f"Expected strategy.method: {method}, got {selected!r}.")
    if "num_mcmoves" in strategy:
        raise ValueError("strategy.num_mcmoves was renamed to strategy.steps_per_chain.")
    if selected == "simulated_annealing" and "annealing" in strategy:
        raise ValueError("Use strategy.temperatures for the temperature of each SA generation and strategy.simulation for its MD protocol.")
    if selected == "simulated_annealing" and "minimisation" in strategy:
        raise ValueError("Move strategy.minimisation into the main runtime and the MD executor into strategy.simulation.")
    unknown = strategy.keys() - allowed[selected] - {"method"}
    if unknown:
        raise ValueError(
            f"Unsupported {selected} strategy settings: {', '.join(sorted(unknown))}. "
            "Crossover parent compatibility is determined automatically by the operator."
        )
    operators = strategy.get("operators")
    if selected == "genetic_algorithm" and operators is not None and not isinstance(operators, Mapping):
        raise ValueError("strategy.operators must be a mapping for genetic algorithms.")
    return copy.deepcopy(dict(strategy))


def split_global_strategy(strategy):
    """Separate public shared settings from one algorithm strategy."""
    if not isinstance(strategy, Mapping):
        raise ValueError("global_optimisation requires a strategy mapping with strategy.method.")
    public = copy.deepcopy(dict(strategy))
    shared = {key: public.pop(key) for key in SHARED_STRATEGY_SETTINGS if key in public}
    return validate_strategy(public), shared


def reject_legacy_settings(parameters):
    moved_sections = {
        "objective": "population.objective",
        "convergence": "strategy.convergence",
        "use_archive": "strategy.use_archive",
    }
    moved_top_level = moved_sections.keys() & parameters.keys()
    if moved_top_level:
        raise ValueError(
            "Move global_optimisation settings into the three-section layout: "
            + ", ".join(
                f"{key} -> {moved_sections[key]}" for key in sorted(moved_top_level)
            )
        )
    if "num_mcmoves" in parameters:
        raise ValueError("num_mcmoves moved to strategy.steps_per_chain.")
    if "mcworker" in parameters:
        raise ValueError("BH mcworker was removed; move calculation settings into top-level runtime.")
    if "builder" in parameters:
        raise ValueError("Use system.builders and system.initial.builder_allocations instead of builder.")
    if "recipe" in parameters:
        raise ValueError(
            "global_optimisation has no recipe wrapper; move population construction "
            "under system and search settings under strategy."
        )
    moved = {"operators", "steps_per_chain", "selection", "reproduction", "mutation", "completion", "substrate"}
    moved &= parameters.keys()
    if moved:
        raise ValueError(
            "Move search settings under strategy: "
            + ", ".join(f"{key} -> strategy.{key}" for key in sorted(moved))
        )


def create_global_optimisation(
    system=None, strategy=None, random_seed=None, population=None,
):
    """Dispatch a three-section global-optimisation configuration."""
    if system is not None and population is not None:
        raise ValueError("Use population or legacy system, not both.")
    system = population if population is not None else system
    strategy, shared = split_global_strategy(strategy)
    if isinstance(system, Mapping) and 'objective' in system:
        if 'objective' in shared:
            raise ValueError('Use population.objective or legacy strategy.objective, not both.')
        system = copy.deepcopy(dict(system))
        shared['objective'] = system.pop('objective')
    convergence = shared.get("convergence")
    common = dict(
        population=system, strategy=strategy, objective=shared.get("objective"),
        random_seed=random_seed, use_archive=shared.get("use_archive", True),
    )
    if strategy["method"] == "simulated_annealing":
        from ..simulated_annealing.population import PopulationAnnealing
        return PopulationAnnealing(convergence=convergence, **common)
    if strategy["method"] == "genetic_algorithm":
        from ..genetic_algorithm.engine import GeneticAlgorithmBroadcaster

        if convergence is None:
            raise ValueError("Genetic algorithm requires convergence settings.")
        return GeneticAlgorithmBroadcaster(convergence=convergence, **common)
    from ..basin_hopping.engine import BasinHopping

    return BasinHopping(convergence=convergence, **common)


class PopulationBasedExploration(BaseExploration):
    """Common population setup; subclasses own selection and execution."""

    def __init__(self, population, strategy, *args, **kwargs):
        reject_legacy_settings(kwargs)
        super().__init__(*args, **kwargs)
        self.strategy_config = validate_strategy(strategy)
        self.random_streams = RandomStreamRegistry(self.random_seed)
        self.rng = self.random_streams.get("engine")
        self.population_config = PopulationConfig(population, rng=self.random_streams.get("population"))
        if self.population_config.fragment_detection["enabled"] and self.strategy_config["method"] != "basin_hopping":
            raise ValueError("system.search_units.connectivity.rebuild currently supports only basin_hopping.")
        self.periodic = self.population_config.periodic
        self.preserve_fragments = self.population_config.preserve_fragments
        self.population_comparator = create_population_comparator(
            self.population_config.comparator_config, self.periodic,
            self.random_streams.get("population/comparator"),
            search_space=self.population_config.search_space,
        )
        self.population = Population(
            self.population_config.retained_size,
            self.population_comparator, self.population_config.use_extinct,
            fitness=self.population_config.fitness,
        )
        self._configure_population_strategy()
        self.builders = self.population_config.initialise_builders(population, self.random_streams)
        self.reference_builder_name = self.population_config.reference_builder_name
        self.generator = self.builders[self.reference_builder_name]
        if self.population_config.modern_layout:
            self.generator = self.population_config.construction.search_reference(
                self.builders, self.generator, self.random_seed)
        self.worker = None

    def _prepare_search_runtime(self, runtime):
        policy = self.population_config.search_space
        prepared = policy.prepare_runtime(runtime)
        prepared = self.population_config.constraints.prepare_runtime(prepared)
        simulation = self.strategy_config.get("simulation")
        if simulation is not None:
            simulation = self.population_config.constraints.prepare_runtime({"executor": simulation})["executor"]
            self.strategy_config["simulation"] = simulation
        policy.bind_runtime(prepared, simulation)
        return prepared

    def _prepare_population_constraints(self):
        from pathlib import Path
        from ase.db import connect
        from gdpx.structures.tags import validate_fragment_tags
        from gdpx.structures.roles import role_arrays
        database = Path(self.directory) / 'candidates.db'
        if database.exists():
            for row in connect(database).select():
                if row.natoms:
                    atoms = row.toatoms(add_additional_information=True)
                    validate_fragment_tags(atoms)
                    if role_arrays(atoms) is None:
                        raise ValueError('Legacy search without atom roles; migrate seeds and start a new search directory.')
        self.population_config.constraints.bind_directory(self.directory)

    def register_runtime(self, runtime):
        from gdpx.providers.configuration import RuntimeConfig
        definition = runtime.to_dict() if isinstance(runtime, RuntimeConfig) else runtime
        super().register_runtime(self._prepare_search_runtime(definition))

    def register_worker(self, worker, *args, **kwargs):
        from gdpx.execution.factory import create_worker
        candidate = worker[0] if isinstance(worker, list) else worker
        if hasattr(candidate, "as_dict"):
            definition = candidate.as_dict()
            prepared = self._prepare_search_runtime(definition)
            if prepared != definition:
                candidate = create_worker(prepared)
        super().register_worker(candidate, *args, **kwargs)

    def _configure_population_strategy(self):
        """Validate population-dependent policies before constructing builders."""

    def bind_initial_builder(self, name, structures, directory):
        """Replace one existing initial builder without changing its allocation."""
        from pathlib import Path
        from ase import Atoms
        from ase.io import write
        from gdpx.data.array import AtomsNDArray
        from gdpx.structures.builders.direct import DirectBuilder

        allocations = {item["builder"]: item["size"]
                       for item in self.population_config.initial_builder_allocations}
        if name not in self.builders or name not in allocations:
            raise ValueError(f"Builder {name!r} must exist in system.builders and system.initial.builder_allocations.")
        frames = structures.get_marked_structures() if isinstance(structures, AtomsNDArray) else structures
        if not isinstance(frames, (list, tuple)) or not all(isinstance(a, Atoms) for a in frames):
            raise TypeError(f"Builder {name!r} requires structures or a selected AtomsNDArray.")
        size = allocations[name]
        if len(frames) < size:
            raise ValueError(f"Builder {name!r} requires {size} structures; received {len(frames)}.")
        if size == 0:
            return
        frames = self.population_config.clean_initial_structures(list(frames[:size]), name)
        for index, atoms in enumerate(frames):
            self.population_config.validate_candidate(atoms, f"builder {name!r}", index)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # Use a stable file-backed builder so dispatched searches can serialise it.
        import hashlib
        import tempfile
        path = directory / (hashlib.sha256(name.encode()).hexdigest() + ".xyz")
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=path.stem + ".",
                                         suffix=".tmp.xyz", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                write(stream, frames, format="extxyz")
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        builder = DirectBuilder(frames=str(path.resolve()))
        builder.rng = self.random_streams.get(f"builder/{name}")
        self.builders[name] = builder
        if name == self.reference_builder_name:
            self.generator = builder

    def serialise_search(self, parameters):
        result = copy.deepcopy(parameters)
        population = result.pop("population")
        strategy = result.pop("strategy")
        for key in SHARED_STRATEGY_SETTINGS:
            if key in result:
                strategy[key] = result.pop(key)
        from .search_units import serialise_operator_search_units
        if "operators" in strategy:
            strategy["operators"] = serialise_operator_search_units(strategy["operators"], self.population_config.modern_layout)
        system = self.population_config.serialise(population)
        if self.population_config.modern_layout:
            system['objective'] = copy.deepcopy(self.objective)
            strategy.pop('objective', None)
        reference = getattr(self, "reference_builder_name", "init")
        if reference != "init" and not self.population_config.modern_layout:
            system["reference_builder"] = reference
        return dict(
            method="global_optimisation", random_seed=self.random_seed,
            **({"population": system} if self.population_config.modern_layout else {"system": system}), strategy=strategy, **result,
            runtime=copy.deepcopy(self.runtime_as_dict()),
        )
