"""Structured wall configuration, native rendering, and physical conventions."""

from copy import deepcopy

import pytest
from ase import Atoms
from ase.calculators.lammps import unitconvert

from gdpx.providers import get_provider_manager, MaterializationError, ProviderConfigurationError
from gdpx.providers.configuration import RuntimeConfig, expand_runtime_configs
from gdpx.providers.wall import HarmonicWall, HarmonicWallFactory


def wall_parameters(**overrides):
    return dict(face="zhi", position=25.0, strength=2.0, cutoff=2.0,
                group="mobile", allow_periodic=True, **overrides)


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model.pt2"
    model.write_bytes(b"input-rendering fixture")
    return {
        "potential": {"provider": "deepmd", "backend": "lammps",
                      "parameters": {"model": str(model), "type_list": ["H"]}},
        "modifiers": [{"provider": "wall", "method": "harmonic", "parameters": wall_parameters()}],
        "executor": {"provider": "lammps", "method": "md", "parameters": {
            "setup": {"ensemble": {"method": "nvt", "temperature": 400},
                      "timestep": 0.5, "constraint": "zbot 1"},
            "stop": {"steps": 8000000},
        }},
    }


def atoms_fixture():
    return Atoms("H3", positions=[[1, 1, 2], [1, 1, 22], [1, 1, 24]],
                 cell=[10, 10, 28.22], pbc=True)


@pytest.mark.parametrize("restart", [False, True])
def test_native_wall_survives_runtime_and_renders_with_legacy_fixes(config, tmp_path, restart):
    config["executor"]["parameters"]["setup"]["extra_fix"] = ["mobile momentum 100 linear 1 1 0"]
    runtime = get_provider_manager().resolve_runtime(config)
    assert runtime.config.modifiers[0].backend == "lammps"
    saved = runtime.config.to_dict()
    assert RuntimeConfig.from_mapping(saved).to_dict() == saved
    setting = runtime.executor.setting
    calc = runtime.executor.calc
    calc.directory = str(tmp_path / "render")
    calc.type_list = ["H"]
    params = setting.get_init_params()
    params.update(setting.get_run_params())
    calc.set(task="md", steps=params["steps"], constraint=params["constraint"],
             extra_fix=params["extra_fix"], dynamics="\n".join(setting.get_simulation_inputs(12345)))
    if restart:
        calc.set(read_restart="restart.100000.data")
    calc.write_input(atoms_fixture())
    text = (tmp_path / "render/in.lammps").read_text()
    assert "fix gdpx_modifier_0 mobile wall/harmonic zhi 25 2 0.0 2 units box pbc yes" in text
    assert "fix_modify gdpx_modifier_0 energy yes" in text
    assert "extra0" in text and "momentum 100" in text
    assert text.index("group mobile") < text.index("wall/harmonic") < text.index("run ")
    assert "8000000" in text
    assert ("read_restart" in text) == restart
    assert not config["modifiers"][0].get("backend")  # Input mapping remains unchanged.


def test_two_walls_and_four_temperature_broadcasts(config):
    other = deepcopy(config["modifiers"][0])
    other["parameters"].update(face="zlo", position=1.0)
    config["modifiers"].append(other)
    config["executor"]["broadcast"] = {"setup.ensemble.temperature": [400, 500, 600, 700]}
    runtimes = [get_provider_manager().resolve_runtime(cfg) for cfg in expand_runtime_configs(config)]
    assert [runtime.executor.setting.temp for runtime in runtimes] == [400, 500, 600, 700]
    for runtime in runtimes:
        calc = runtime.executor.calc
        calc.set(constraint="zbot 1")
        text = calc._write_fixes_section(atoms_fixture())
        assert "fix gdpx_modifier_0" in text and "fix gdpx_modifier_1" in text
        assert text.count("energy yes") == 2


@pytest.mark.parametrize("field,value", [
    ("face", "top"), ("group", "undefined"), ("allow_periodic", "yes"),
    ("position", float("nan")), ("position", True), ("strength", -1),
    ("strength", 0), ("strength", float("inf")), ("cutoff", 0), ("cutoff", "2"),
])
def test_invalid_parameters_fail_early(field, value):
    params = wall_parameters()
    params[field] = value
    with pytest.raises(ProviderConfigurationError):
        HarmonicWallFactory().create(params)


def test_unknown_and_missing_parameters():
    with pytest.raises(ProviderConfigurationError, match="Unknown wall parameters"):
        HarmonicWallFactory().create({**wall_parameters(), "strenth": 2})
    with pytest.raises(ProviderConfigurationError, match="Missing wall parameters"):
        HarmonicWallFactory().create({"face": "zhi"})


@pytest.mark.parametrize("face", ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"])
def test_all_faces(face):
    atoms = Atoms("H", positions=[[5, 5, 5]], cell=[10, 10, 10], pbc=False)
    wall = HarmonicWall(face, 1 if face.endswith("lo") else 9, 2, 2)
    assert f"wall/harmonic {face}" in wall.get_lammps_commands(
        atoms, fix_id="wall", units="metal", constraint=None)[0]


def test_geometry_and_group_validation():
    atoms = atoms_fixture()
    params = wall_parameters()
    def render(**changes):
        return HarmonicWall(**{**params, **changes}).get_lammps_commands(
            atoms, fix_id="wall", units="metal", constraint="zbot 1")
    with pytest.raises(ProviderConfigurationError, match="periodic"):
        render(allow_periodic=False)
    with pytest.raises(ProviderConfigurationError, match="strictly inside"):
        render(position=29)
    with pytest.raises(ProviderConfigurationError, match="on or beyond"):
        render(position=24)
    # Frozen atom is beyond a lower wall but is deliberately not in the group.
    render(face="zlo", position=3)
    with pytest.raises(ProviderConfigurationError, match="on or beyond"):
        render(face="zlo", position=3, group="all")
    atoms.cell[1, 0] = 1
    with pytest.raises(ProviderConfigurationError, match="orthorhombic"):
        render()


def test_empty_group_and_unsupported_units():
    atoms = atoms_fixture()
    wall = HarmonicWall(**{**wall_parameters(), "group": "frozen"})
    with pytest.raises(ProviderConfigurationError, match="no atoms"):
        wall.get_lammps_commands(atoms, fix_id="wall", units="metal", constraint=None)
    with pytest.raises(ProviderConfigurationError, match="metal and real"):
        wall.get_lammps_commands(atoms, fix_id="wall", units="lj", constraint="zbot 1")


def test_strength_converts_from_ev_per_angstrom_squared_to_real_units():
    wall = HarmonicWall(**wall_parameters())
    command = wall.get_lammps_commands(atoms_fixture(), fix_id="wall", units="real", constraint="zbot 1")[0]
    strength = float(command.split()[6])
    assert strength == pytest.approx(unitconvert.convert(2.0, "energy", "ASE", "real"))
    assert strength > 40  # Not accidentally treating 2 eV as 2 kcal/mol.


def test_native_wall_rejects_ase_executor(config):
    config["potential"] = {"provider": "emt"}
    config["executor"] = {"provider": "ase", "method": "spc"}
    with pytest.raises(MaterializationError, match="LAMMPS executor"):
        get_provider_manager().resolve_runtime(config)


def test_unsupported_backend_rejected(config):
    config["modifiers"][0]["backend"] = "ase"
    with pytest.raises(MaterializationError, match="supported backends: lammps"):
        get_provider_manager().resolve_runtime(config)
