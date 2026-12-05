import numpy as np
import pytest
from ase import Atoms

from gdpx.analysis.selectors import create_selector
from gdpx.data.array import AtomsNDArray


def frame(heights, *, pbc=True, cell=None):
    cell = np.diag([10., 10., 10.]) if cell is None else cell
    return Atoms("H" * len(heights), scaled_positions=[[.2, .3, z] for z in heights],
                 cell=cell, pbc=pbc)


def select(tmp_path, frames, **options):
    config = dict(method="position", group_expression="symbol H", component="z",
                  coordinate_system="fractional", range=[.35, .70], wrap=True)
    config.update(options)
    selector = create_selector(config)
    selector.directory = tmp_path
    data = frames if isinstance(frames, AtomsNDArray) else AtomsNDArray(frames)
    selector.select(data)
    return np.argwhere(data.markers).tolist()


def test_all_group_atoms_must_be_in_range(tmp_path):
    frames = [frame([.5, .6]), frame([.5, .9]), frame([.02, .6]), frame([.2, .8])]
    assert select(tmp_path, frames) == [[0]]


def test_periodic_crossing_and_multiple_cell_translations(tmp_path):
    frames = [frame([.5, .6]), frame([2.5, -1.4]), frame([1.02, .6]), frame([-.02, .6])]
    original = [a.positions.copy() for a in frames]
    assert select(tmp_path, frames) == [[0], [1]]
    for atoms, positions in zip(frames, original):
        np.testing.assert_array_equal(atoms.positions, positions)


def test_endpoints_are_inclusive_after_wrapping(tmp_path):
    frames = [frame([.35, .70]), frame([1.35, 1.70]), frame([.35 - 1e-8]), frame([.70 + 1e-8])]
    assert select(tmp_path, frames) == [[0], [1]]


def test_wrapping_seam_and_custom_interval(tmp_path):
    assert select(tmp_path / "standard", [frame([1.0]), frame([-.01])], range=[0., .1]) == [[0]]
    assert select(tmp_path / "custom", [frame([.98]), frame([2.98]), frame([.2])],
                  range=[-.05, .05], wrap=[-.1, .9]) == [[0], [1]]


def test_nonperiodic_axis_is_never_wrapped(tmp_path):
    frames = [frame([.5], pbc=[True, True, False]), frame([1.5], pbc=[True, True, False])]
    assert select(tmp_path, frames) == [[0]]


def test_wrap_can_be_disabled(tmp_path):
    assert select(tmp_path, [frame([.5]), frame([1.5])], wrap=False) == [[0]]


def test_fractional_coordinates_use_full_triclinic_cell(tmp_path):
    cell = [[10, 0, 4], [2, 10, 3], [3, 1, 20]]
    assert select(tmp_path, [frame([.5], cell=cell), frame([1.02], cell=cell)]) == [[0]]


def test_cartesian_wrapping_uses_cell_vectors(tmp_path):
    cell = [[10, 0, 4], [2, 10, 3], [3, 1, 20]]
    # Cartesian z = .2*4 + .3*3 + .5*20 = 11.7, not fractional z*cell[2,2].
    assert select(tmp_path, [frame([.5], cell=cell), frame([2.5], cell=cell)],
                  coordinate_system="cartesian", range=[11.6, 11.8]) == [[0], [1]]


@pytest.mark.parametrize("component,positions", [("x", [5, 0, 0]), ("y", [0, 5, 0]), ("z", [0, 0, 5])])
def test_nonperiodic_cartesian_requires_no_cell(tmp_path, component, positions):
    atoms = Atoms("H", positions=[positions])
    assert select(tmp_path, [atoms], coordinate_system="cartesian", component=component,
                  range=[4, 6]) == [[0]]


def test_group_expression_checks_only_requested_atoms(tmp_path):
    atoms = Atoms("TiOH", scaled_positions=[[0, 0, .1], [0, 0, .5], [0, 0, .6]],
                  cell=[10]*3, pbc=True)
    escaped = atoms.copy()
    escaped.positions[1, 2] = .2
    assert select(tmp_path, [atoms, escaped],
                  group_expression="id 2:3 and (symbol O or symbol H)") == [[0]]


def test_null_group_checks_all_atoms(tmp_path):
    assert select(tmp_path, [frame([.5, .6]), frame([.5, .1])], group_expression=None) == [[0]]


def test_empty_groups_and_nonfinite_positions_are_rejected(tmp_path):
    bad = frame([.5]); bad.positions[0, 2] = np.nan
    assert select(tmp_path, [Atoms(), Atoms("Ti"), bad]) == []


def test_ragged_arrays_preserve_existing_selection(tmp_path):
    data = AtomsNDArray([[frame([.5]), frame([.6])], [frame([.1])]])
    data.markers = [[0, 1], [1, 0]]
    assert select(tmp_path, data) == [[0, 1]]


@pytest.mark.parametrize("cell", [np.zeros((3, 3)), np.diag([10, 10, 0]), np.full((3, 3), np.nan)])
def test_fractional_filter_rejects_invalid_cells(tmp_path, cell):
    atoms = Atoms("H", positions=[[0, 0, 5]], cell=cell)
    with pytest.raises(ValueError, match="nonsingular cell"):
        select(tmp_path, [atoms])


@pytest.mark.parametrize("options", [
    {"range": [.7, .3]}, {"range": [0]}, {"range": [0, np.inf]},
    {"range": [True, 1]}, {"range": [None, .7]}, {"range": "0 1"},
    {"component": "q"}, {"coordinate_system": "scaled"}, {"group_expression": ""},
    {"group_expression": 3}, {"wrap": "yes"}, {"wrap": [0, .5]},
    {"wrap": [False, True]}, {"wrap": [0, np.nan]}, {"group_by": "axis 0"},
])
def test_invalid_configuration_is_rejected(options):
    config = dict(method="position", range=[.35, .7])
    config.update(options)
    with pytest.raises((ValueError, TypeError)):
        create_selector(config)
