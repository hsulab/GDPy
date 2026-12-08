import pytest
from ase import Atoms

from gdpx.providers.vasp.magnetism import resolve_magmom_init


def test_numeric_list_and_frozen_provider_configuration():
    from gdpx.providers.vasp import VaspPotentialFactory

    atoms = Atoms("TiCoOTi")
    values = [0, 2.0, 0, -1]
    spec = VaspPotentialFactory().create({"magmom_init": values})
    assert resolve_magmom_init(atoms, values) == [0.0, 2.0, 0.0, -1.0]
    assert resolve_magmom_init(atoms, spec.parameters["magmom_init"]) == [0.0, 2.0, 0.0, -1.0]
    assert values == [0, 2.0, 0, -1]


@pytest.mark.parametrize("values", [
    [], [0, 2], [0, 2, 0, -1, 0], [0, "2", 0, -1], [0, True, 0, -1],
    [0, None, 0, -1], [0, [0, 0, 2], 0, -1], [0, float("nan"), 0, -1],
    [0, float("inf"), 0, -1], [0, 2j, 0, -1],
])
def test_numeric_list_rejects_invalid_length_or_values(values):
    with pytest.raises(ValueError, match="magmom_init"):
        resolve_magmom_init(Atoms("TiCoOTi"), values)


def test_co4_initialization_matches_requested_atom_ids():
    atoms = Atoms("O128Ti64Co4")
    moments = resolve_magmom_init(atoms, "default = 0; symbol Co = 2; id 132 163 183 191 = -1")
    assert moments[192:] == [2.0] * 4
    assert [i + 1 for i, m in enumerate(moments) if m == -1] == [132, 163, 183, 191]
    assert sum(moments) == 4.0
    assert sum(m != 0 for m in moments) == 8
    grouped = {"symbol Co": 2, "symbol Ti and id 132 163 183 191": -1}
    assert resolve_magmom_init(atoms, grouped) == moments


def test_group_mapping_survives_frozen_provider_configuration():
    from gdpx.providers.vasp import VaspPotentialFactory

    settings = {"symbol Ti or symbol Co": 1, "symbol Ti and id 4": -1}
    spec = VaspPotentialFactory().create({"magmom_init": settings})
    assert resolve_magmom_init(Atoms("TiCoOTi"), spec.parameters["magmom_init"]) == [1, 1, 0, -1]


@pytest.mark.parametrize("settings, expected", [
    ({"symbol Co": 2}, [0, 2, 0, 0]),
    ({"Co": 2, "id 4": -1}, [0, 2, 0, -1]),
    ({"not symbol Co": -1, "id 1:2": 2}, [2, 2, -1, -1]),
    ({"symbol Ti and ztop 1": -1}, [0, 0, 0, -1]),
    ({"symbol Fe": 2}, [0, 0, 0, 0]),
])
def test_group_mapping_defaults_and_override_order(settings, expected):
    atoms = Atoms("TiCoOTi", positions=[[0, 0, z] for z in range(4)])
    assert resolve_magmom_init(atoms, settings) == expected


@pytest.mark.parametrize("settings", [
    {"symbol Co": "2"}, {"symbol Co": True}, {"symbol Co": float("nan")},
    {"symbol Co": [0, 0, 2]}, {"id 0 and symbol O": -1}, {"unknown Co": 2},
    {None: 2}, {"": 2},
])
def test_invalid_group_mapping(settings):
    with pytest.raises(ValueError, match="magmom_init"):
        resolve_magmom_init(Atoms("TiCoOTi"), settings)


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"Co": 2.0}, [1.0, 2.0, 1.0, 1.0]),
        ("symbol Co = 2", [0.0, 2.0, 0.0, 0.0]),
        ("default = 1; symbol Ti = -1; id 4 = -2;", [-1.0, 1.0, 1.0, -2.0]),
        ("default = 1; not (symbol Ti or symbol Co) = 0", [1.0, 1.0, 0.0, 1.0]),
        ("id 1:2 = 2; index 1 = -1", [2.0, -1.0, 0.0, 0.0]),
        ("symbol Ti and ztop 1 = -1", [0.0, 0.0, 0.0, -1.0]),
        ("symbol Ti = -1; default = 0", [0.0, 0.0, 0.0, 0.0]),
        ("symbol Fe = 2", [0.0, 0.0, 0.0, 0.0]),
        ("default = 1e-2", [0.01] * 4),
    ],
)
def test_rule_semantics_and_legacy_mapping(settings, expected):
    atoms = Atoms("TiCoOTi", positions=[[0, 0, z] for z in range(4)])
    assert resolve_magmom_init(atoms, settings) == expected


@pytest.mark.parametrize(
    "settings",
    [
        "", " ", "symbol Co", "= 2", "default =", "default = nan", "default = inf",
        "default = 1e999", "default = [0, 0, 2]", "symbol Co == 2",
        "default = 0;;symbol Co = 2", "unknown Co = 2", "id 0 = -1",
        "id 5 = -1", "index -1 = -1", "id 0 and symbol O = -1",
        "symbol Co = __import__('os')", "__import__('os') = 2", [0, 1],
    ],
)
def test_invalid_rules_fail_without_evaluating_python(settings):
    with pytest.raises(ValueError, match="magmom_init"):
        resolve_magmom_init(Atoms("TiCoOTi"), settings)
