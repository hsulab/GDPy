"""Public global-optimisation configuration and operator-defined parent selection."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from ase import Atoms

from gdpx.exploration.factory import create_exploration
from gdpx.exploration.population import PopulationBasedExploration
from gdpx.exploration.population.config import PopulationConfig
from gdpx.exploration.genetic_algorithm.selection import GeneticParentSelector
from gdpx.exploration.genetic_algorithm.generation import GeneticGenerationManager
from gdpx.exploration.population.population import compute_population_fitness

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/global_optimisation"


def config(method="genetic_algorithm"):
    return yaml.safe_load((EXAMPLES / method / "cu8.yaml").read_text())


def engine_for(parameters):
    result = create_exploration(parameters)
    return result[0] if isinstance(result, list) else result


def test_bh_fragment_detection_configuration():
    parameters = config("basin_hopping")
    assert engine_for(parameters).fragment_policy is None
    parameters["system"]["fragment_detection"] = {"enabled": True}
    engine = engine_for(parameters)
    assert engine.fragment_policy is not None
    assert engine.population_config.require_tags
    engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
    assert engine.as_dict()["system"]["search_units"]["connectivity"]["rebuild"] is True
    with pytest.raises(ValueError, match="explicit ASE tags"):
        engine.population_config.validate_candidate(Atoms("Cu", pbc=engine.periodic), "seed")
    parameters["system"]["fragment_detection"] = {"enabled": "true"}
    with pytest.raises(ValueError, match="fragment_detection.enabled must be a boolean"):
        engine_for(parameters)
    parameters = config()
    parameters["system"]["fragment_detection"] = {"enabled": True}
    with pytest.raises(ValueError, match="only basin_hopping"):
        engine_for(parameters)


def test_identical_population_can_be_used_by_both_strategies():
    ga = config()
    bh = config("basin_hopping")
    bh["system"] = copy.deepcopy(ga["system"])
    originals = copy.deepcopy((ga, bh))
    first, second = engine_for(ga), engine_for(bh)
    assert isinstance(first, PopulationBasedExploration)
    assert isinstance(second, PopulationBasedExploration)
    assert (ga, bh) == originals
    for engine in (first, second):
        engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
        saved = engine.as_dict()
        assert saved["method"] == "global_optimisation"
        assert set(saved) == {"method", "random_seed", "system", "strategy", "runtime"}
        assert "recipe" not in saved and "operators" not in saved
        assert saved["strategy"]["method"] in ("genetic_algorithm", "basin_hopping")
        assert saved["strategy"]["convergence"] == {"generation": 1}
        assert saved["strategy"]["use_archive"] is True
        assert "objective" not in saved["strategy"]
        saved.pop("runtime")
        assert type(engine_for(saved)) is type(engine)


@pytest.mark.parametrize("change,message", [
    (lambda c: c.pop("strategy"), "strategy mapping"),
    (lambda c: c.update(population=c.pop("system")), "population -> system"),
    (lambda c: c.update(convergence=c["strategy"].pop("convergence")), "convergence -> strategy.convergence"),
    (lambda c: c.update(objective={"target": "energy"}), "objective -> strategy.objective"),
    (lambda c: c.update(use_archive=False), "use_archive -> strategy.use_archive"),
    (lambda c: c["strategy"].pop("method"), "strategy.method"),
    (lambda c: c["strategy"].update(method=[]), "strategy.method"),
    (lambda c: c["strategy"].update(method="unknown"), "strategy.method"),
    (lambda c: c.update(recipe={}), "no recipe wrapper"),
    (lambda c: c.update(operators={}), "strategy.operators"),
    (lambda c: c["system"].update(name="variable"), "compatibility is automatic"),
    (lambda c: c["system"].update(substrate={}), "strategy.substrate"),
    (lambda c: c["system"]["generation"].update(mutation={}), "strategy.mutation"),
    (lambda c: c["strategy"].update(selection={"group_by_composition": False}), "automatically"),
    (lambda c: c["strategy"].update(steps_per_chain=1), "Unsupported"),
    (lambda c: c["strategy"].update(operators=[]), "must be a mapping"),
    (lambda c: c["strategy"]["reproduction"].update(size=3), "exceed"),
    (lambda c: c["strategy"].pop("completion"), "builder_proportions"),
])
def test_invalid_settings_fail_before_builder_construction(monkeypatch, change, message):
    parameters = config()
    change(parameters)
    monkeypatch.setattr(PopulationConfig, "initialise_builders",
                        lambda *args: pytest.fail("constructed builders for an invalid search"))
    with pytest.raises(ValueError, match=message):
        create_exploration(parameters)


def candidate(index, symbols="Cu2", tags=(1, 2), score=1.0):
    atoms = Atoms(symbols, positions=[[index, 0, 0], [index + 2, 0, 0]], tags=tags)
    atoms.info = {"confid": index, "key_value_pairs": {"raw_score": score}, "data": {}}
    return atoms


@pytest.mark.parametrize("allow_variable", [None, False, True])
@pytest.mark.parametrize("difference", ["composition", "ordering", "tags", "substrate", "empty_substrate", "none"])
def test_generation_uses_operator_compatibility(allow_variable, difference):
    first = candidate(1, "CuAg" if difference == "ordering" else "Cu2")
    second = candidate(2, "AgCu" if difference == "ordering" else
                       "Ag2" if difference == "composition" else "Cu2")
    if difference == "tags":
        second.set_tags([1, 1])
    if difference == "substrate":
        first.set_tags([0, 1])
        second.set_tags([0, 1])
    strategy = config()["strategy"]
    strategy.pop("convergence")
    strategy["substrate"] = {"distance_tolerance": 0.1 if difference in ("substrate", "empty_substrate") else -1.0}
    population = SimpleNamespace(candidates=(first, second), similarity_counts={})
    observed = []

    class StopSelection(Exception):
        pass

    def inspect_pair(pool, *, compatible):
        observed.append(compatible(first, second))
        raise StopSelection

    manager = GeneticGenerationManager(
        strategy, PopulationConfig(config()["system"]), population,
        SimpleNamespace(select_pair=inspect_pair), np.random.default_rng(1))
    pairing = SimpleNamespace()
    if allow_variable is not None:
        pairing.allow_variable_composition = allow_variable
    operators = {"mobile": {"pairing": pairing, "mutations": SimpleNamespace(oplist=[])}}
    with pytest.raises(StopSelection):
        manager._reproduce(None, 1, population, operators)
    assert observed == [allow_variable is True or difference in ("none", "empty_substrate")]


def test_compatible_pair_selection_weights_and_borrowing():
    frames = (candidate(1, score=2), candidate(2, score=3), candidate(3, "Ag2", score=20))
    population = SimpleNamespace(candidates=frames, similarity_counts={1: 3})
    calls = []

    class RecordChoices:
        def choice(self, indices, p):
            calls.append((list(indices), p.copy()))
            return indices[0]

    selector = GeneticParentSelector(RecordChoices())
    selector.participation = {2: 8}
    pair = selector.select_pair(population, compatible=lambda a, b: np.array_equal(a.numbers, b.numbers))
    assert pair[0] is frames[0] and pair[1] is frames[1]
    assert calls[0][0] == [0, 1]  # Isolated high-fitness candidate cannot be first.
    expected = compute_population_fitness(frames)[:2] / np.sqrt([1, 9]) / np.sqrt([4, 1])
    np.testing.assert_allclose(calls[0][1], expected / expected.sum())
    assert calls[1][0] == [1]
    calls.clear()
    selector.select_one(population)
    assert calls[0][0] == [0, 1, 2]  # Standalone mutation sees the entire pool.


def test_pair_selection_restart_and_metadata_immutability():
    frames = (candidate(1), candidate(2), candidate(3, "Ag2"))
    population = SimpleNamespace(candidates=frames, similarity_counts={})
    info = copy.deepcopy([a.info for a in frames])
    rng = np.random.default_rng(13)
    selector = GeneticParentSelector(rng)
    compatible = lambda a, b: np.array_equal(a.numbers, b.numbers)
    selector.select_pair(population, compatible=compatible)
    state = copy.deepcopy(rng.bit_generator.state)
    expected = [selector.select_pair(population, compatible=compatible)[0].info["confid"] for _ in range(20)]
    rng.bit_generator.state = state
    assert [selector.select_pair(population, compatible=compatible)[0].info["confid"] for _ in range(20)] == expected
    assert [a.info for a in frames] == info


@pytest.mark.parametrize("location", ["top", "strategy"])
def test_bh_old_chain_length_has_actionable_migration(location):
    parameters = config("basin_hopping")
    steps = parameters["strategy"].pop("steps_per_chain")
    target = parameters if location == "top" else parameters["strategy"]
    target["num_mcmoves"] = steps
    with pytest.raises(ValueError, match="strategy.steps_per_chain"):
        create_exploration(parameters)


@pytest.mark.parametrize("use_fragments", [False, True])
def test_bh_grouping_controls_rattle_without_overwriting_tags(use_fragments):
    parameters = config("basin_hopping")
    parameters["system"]["use_fragments"] = use_fragments
    parameters["strategy"]["operators"] = [dict(method="rattle",
        particles=["H2O"] if use_fragments else ["H"],
        rattle_strength=0.2, rattle_prop=1., skip_distance_check=True)]
    engine = engine_for(parameters)
    atoms = Atoms("OHHO", positions=[[5, 5, 5], [6, 5, 5], [5, 6, 5], [1, 1, 1]],
                  tags=[1, 1, 1, 0], cell=[20]*3, pbc=True)
    engine.population_config.validate_candidate(atoms, "seed")
    original, tags = atoms.positions.copy(), atoms.get_tags().copy()
    proposal = engine.operators[0].propose(atoms, np.random.default_rng(42))
    assert proposal.valid
    delta = atoms.positions - original
    np.testing.assert_array_equal(atoms.get_tags(), tags)
    np.testing.assert_array_equal(delta[3], 0.)
    if use_fragments:
        np.testing.assert_allclose(delta[:3], np.broadcast_to(delta[0], (3, 3)), atol=1e-12)
    else:
        np.testing.assert_array_equal(delta[0], 0.)
        assert not np.allclose(delta[1], delta[2])
    proposal.rollback()
    np.testing.assert_array_equal(atoms.positions, original)
    np.testing.assert_array_equal(atoms.get_tags(), tags)


def test_use_fragments_alias_and_ga_configuration():
    parameters = config()
    parameters["system"].pop("preserve_fragments", None)
    parameters["system"]["use_fragments"] = False
    engine = engine_for(parameters)
    assert not engine.preserve_fragments
    parameters["system"]["preserve_fragments"] = True
    with pytest.raises(ValueError, match="conflicts"):
        engine_for(parameters)
    parameters["system"].pop("preserve_fragments")
    parameters["system"]["use_fragments"] = "false"
    with pytest.raises(ValueError, match="use_fragments must be a boolean"):
        engine_for(parameters)


@pytest.mark.parametrize("settings", [True, {"enabled": 1}, {"bond_ratio": 0},
    {"bond_ratio": float("nan")}, {"bond_cutoffs": {"O-H": -1}},
    {"bond_cutoffs": {"O-H": 1.2, "H-O": 1.3}}, {"unknown": 1}])
def test_invalid_fragment_detection_settings(settings):
    parameters = config("basin_hopping")
    parameters["system"]["fragment_detection"] = settings
    with pytest.raises(ValueError):
        engine_for(parameters)


@pytest.mark.parametrize("default", [False, True])
def test_bh_operator_grouping_overrides_with_detection(default):
    parameters = config("basin_hopping")
    parameters["system"]["use_fragments"] = default
    parameters["system"]["fragment_detection"] = {"enabled": True}
    parameters["strategy"]["operators"] = [
        dict(method="rattle", particles=["H"], use_fragments=False,
             rattle_prop=1., skip_distance_check=True),
        dict(method="rattle", particles=["H2O"], use_fragments=True,
             rattle_prop=1., skip_distance_check=True),
    ]
    original = copy.deepcopy(parameters)
    engine = engine_for(parameters)
    assert [op.use_fragments for op in engine.operators] == [False, True]
    assert engine.fragment_policy is not None
    assert parameters == original
    atoms = Atoms("OHH", positions=[[5, 5, 5], [6, 5, 5], [5, 6, 5]],
                  tags=[1, 1, 1], cell=[20]*3, pbc=True)
    engine.population_config.validate_candidate(atoms, "seed")
    before = atoms.positions.copy()
    for index, op in enumerate(engine.operators):
        proposal = op.propose(atoms, np.random.default_rng(9))
        assert proposal.valid
        delta = atoms.positions - before
        if index == 0:
            np.testing.assert_array_equal(delta[0], 0.)
            assert not np.allclose(delta[1], delta[2])
        else:
            np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape))
        np.testing.assert_array_equal(atoms.get_tags(), [1, 1, 1])
        proposal.rollback()
    engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
    saved = engine.as_dict()
    saved.pop("runtime")
    restored = engine_for(saved)
    assert [op.use_fragments for op in restored.operators] == [False, True]


@pytest.mark.parametrize("value", [None, "false", 0])
def test_bh_operator_grouping_override_requires_boolean(value):
    parameters = config("basin_hopping")
    parameters["strategy"]["operators"][0]["use_fragments"] = value
    with pytest.raises(ValueError, match="use_fragments must be a boolean"):
        engine_for(parameters)


def test_ga_parses_mixed_operator_overrides_without_mutating_input():
    engine = engine_for(config())
    params = {"mutation": [dict(method="rattle", use_fragments=False),
                           dict(method="rattle", use_fragments=True)]}
    original = copy.deepcopy(params)
    result = engine._parse_group_operators("mobile", params, {"blmin": {(29, 29): 1.0}})
    assert [op.use_tags for op in result["mutations"].oplist] == [False, True]
    assert params == original


def test_nested_fragments_settings_and_canonical_roundtrip():
    parameters = config("basin_hopping")
    parameters["system"]["fragments"] = dict(use_fragments=True, rebuild=True,
        bond_ratio=1.4, bond_cutoffs={"O-H": 1.25})
    parameters["strategy"]["operators"] = [dict(method="rattle", particles=["H"],
        use_fragments=False, rattle_prop=1.)]
    engine = engine_for(parameters)
    assert engine.population_config.use_fragments
    assert not engine.operators[0].use_fragments
    assert engine.fragment_policy.bond_ratio == 1.4
    assert engine.fragment_policy.cutoff(("H", "O")) == 1.25
    engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
    saved = engine.as_dict()
    assert saved["system"]["search_units"] == dict(kind="molecule", connectivity=dict(rebuild=True,
        bonds=dict(scale=1.4, overrides={"H-O": 1.25})))
    assert not ({"use_fragments", "preserve_fragments", "fragment_detection"} & saved["system"].keys())
    saved.pop("runtime")
    restored = engine_for(saved)
    assert restored.fragment_policy.as_dict() == engine.fragment_policy.as_dict()
    assert not restored.operators[0].use_fragments


def test_nested_fragments_defaults_and_legacy_serialization():
    parameters = config("basin_hopping")
    parameters["system"]["fragments"] = {}
    engine = engine_for(parameters)
    assert engine.population_config.fragments == dict(use_fragments=True, rebuild=False,
        bond_ratio=1.2, bond_cutoffs={})
    assert engine.fragment_policy is None
    parameters["system"].pop("fragments")
    parameters["system"]["use_fragments"] = False
    parameters["system"]["fragment_detection"] = {"enabled": True, "bond_ratio": 1.3}
    engine = engine_for(parameters)
    engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
    saved = engine.as_dict()["system"]
    assert saved["search_units"] == dict(kind="atom", connectivity=dict(rebuild=True,
        bonds=dict(scale=1.3, overrides={})))
    assert "fragment_detection" not in saved and "use_fragments" not in saved


@pytest.mark.parametrize("section", [None, False, {"use_fragments": "true"},
    {"rebuild": "false"}, {"enabled": True}, {"bond_ratio": 0},
    {"bond_cutoffs": {"O-H": -1}}])
def test_nested_fragments_validation(section):
    parameters = config("basin_hopping")
    parameters["system"]["fragments"] = section
    with pytest.raises(ValueError):
        engine_for(parameters)


@pytest.mark.parametrize("aliases,section", [
    ({"use_fragments": False}, {"use_fragments": True}),
    ({"fragment_detection": {"enabled": True}}, {"rebuild": False}),
    ({"fragment_detection": {"bond_ratio": 1.3}}, {"bond_ratio": 1.4}),
])
def test_nested_fragments_rejects_conflicting_aliases(aliases, section):
    parameters = config("basin_hopping")
    parameters["system"].update(aliases, fragments=section)
    with pytest.raises(ValueError, match="conflicts"):
        engine_for(parameters)


@pytest.mark.parametrize("kind", ["atom", "molecule"])
def test_search_units_schema_and_mixed_overrides(kind):
    parameters = config("basin_hopping")
    parameters["system"]["search_units"] = dict(kind=kind, connectivity=dict(rebuild=True,
        bonds=dict(scale=1.4, overrides={"O-H": 1.25})))
    parameters["strategy"]["operators"] = [
        dict(method="rattle", search_unit_kind="atom", particles=["H"],
             rattle_prop=1., skip_distance_check=True),
        dict(method="rattle", search_unit_kind="molecule", particles=["H2O"],
             rattle_prop=1., skip_distance_check=True),
        dict(method="rattle", particles=["H2O"] if kind == "molecule" else ["H"],
             rattle_prop=1., skip_distance_check=True)]
    original = copy.deepcopy(parameters)
    engine = engine_for(parameters)
    assert engine.population_config.use_fragments == (kind == "molecule")
    assert [op.use_fragments for op in engine.operators] == [False, True, kind == "molecule"]
    assert engine.fragment_policy.bond_ratio == 1.4
    assert engine.fragment_policy.cutoff(("H", "O")) == 1.25
    atoms = Atoms("OHH", positions=[[5, 5, 5], [6, 5, 5], [5, 6, 5]],
                  tags=[1, 1, 1], cell=[20]*3, pbc=True)
    engine.population_config.validate_candidate(atoms, "seed")
    original_positions = atoms.positions.copy()
    for op in engine.operators:
        proposal = op.propose(atoms, np.random.default_rng(9))
        assert proposal.valid
        delta = atoms.positions - original_positions
        if op.use_fragments:
            np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape))
        else:
            np.testing.assert_array_equal(delta[0], 0.)
            assert not np.allclose(delta[1], delta[2])
        proposal.rollback()
    assert parameters == original
    engine.worker = SimpleNamespace(as_dict=lambda: {"schema_version": 4})
    saved = engine.as_dict()
    assert saved["system"]["search_units"] == dict(kind=kind, connectivity=dict(rebuild=True,
        bonds=dict(scale=1.4, overrides={"H-O": 1.25})))
    assert saved["strategy"]["operators"][0]["search_unit_kind"] == "atom"
    assert "use_fragments" not in saved["strategy"]["operators"][0]
    saved.pop("runtime")
    restored = engine_for(saved)
    assert restored.fragment_policy.as_dict() == engine.fragment_policy.as_dict()
    assert [op.use_fragments for op in restored.operators] == [False, True, kind == "molecule"]


def test_search_units_defaults():
    parameters = config("basin_hopping")
    parameters["system"]["search_units"] = {}
    engine = engine_for(parameters)
    assert engine.population_config.search_units == dict(kind="molecule",
        connectivity=dict(rebuild=False, bonds=dict(scale=1.2, overrides={})))
    assert engine.fragment_policy is None


@pytest.mark.parametrize("settings", [None, False, {"kind": "fragment"}, {"kind": True},
    {"rebuild": True}, {"connectivity": None}, {"connectivity": {"rebuild": "false"}},
    {"connectivity": {"bonds": None}}, {"connectivity": {"bonds": {"scale": 0}}},
    {"connectivity": {"bonds": {"cutoffs": {}}}},
    {"connectivity": {"bonds": {"overrides": {"O-H": 1.2, "H-O": 1.3}}}},
    {"connectivity": {"bonds": {"overrides": {"O-H": -1}}}},
])
def test_search_units_invalid_settings(settings):
    parameters = config("basin_hopping")
    parameters["system"]["search_units"] = settings
    with pytest.raises(ValueError):
        engine_for(parameters)


@pytest.mark.parametrize("kind", [None, True, "fragment", "atoms"])
def test_invalid_search_unit_kind_override(kind):
    parameters = config("basin_hopping")
    parameters["strategy"]["operators"][0]["search_unit_kind"] = kind
    with pytest.raises(ValueError, match="search_unit_kind must be"):
        engine_for(parameters)


def test_search_unit_alias_conflicts():
    parameters = config("basin_hopping")
    parameters["system"].update(search_units={}, use_fragments=True)
    with pytest.raises(ValueError, match="Do not combine"):
        engine_for(parameters)
    parameters["system"].pop("use_fragments")
    parameters["strategy"]["operators"][0].update(search_unit_kind="atom", use_fragments=True)
    with pytest.raises(ValueError, match="conflicts"):
        engine_for(parameters)


def test_ga_search_unit_kind_overrides():
    parameters = config()
    parameters["system"]["search_units"] = dict(kind="atom")
    engine = engine_for(parameters)
    params = {"mutation": [dict(method="rattle", search_unit_kind="atom"),
                           dict(method="rattle", search_unit_kind="molecule")]}
    original = copy.deepcopy(params)
    result = engine._parse_group_operators("mobile", params, {"blmin": {(29, 29): 1.0}})
    assert [op.use_tags for op in result["mutations"].oplist] == [False, True]
    assert params == original
