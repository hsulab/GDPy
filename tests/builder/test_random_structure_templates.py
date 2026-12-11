import copy

import numpy as np
import pytest
from ase import Atoms

from gdpx.structures.builders.random_structure import RandomStructureImprovedModifier


@pytest.mark.parametrize('sort_tags', [False, True])
@pytest.mark.parametrize('sort_counts', [False, True])
@pytest.mark.parametrize('supported', [False, True])
def test_templates_match_generated_layout(tmp_path, sort_tags, sort_counts, supported):
    substrate = Atoms('Pt', positions=[[1, 2, 3]], tags=[10], cell=[20] * 3, pbc=True)
    builder = RandomStructureImprovedModifier(
        composition={'CO': 1, 'H2O': 1}, box=[20] * 3, pbc=True,
        substrates=[substrate] if supported else None,
        sort_by_tags=sort_tags, sort_by_natoms_per_type=sort_counts,
        covalent_ratio=[0, 1e6], random_seed=42, directory=tmp_path / 'builder')
    state = copy.deepcopy(builder.rng.bit_generator.state)
    templates = builder.build_templates()
    assert len(templates) == 1
    assert builder.rng.bit_generator.state == state
    assert not builder.directory.exists()
    np.testing.assert_array_equal(substrate.positions, [[1, 2, 3]])
    assert (builder.substrates is None) == (not supported)
    assert not templates[0].positions.any()
    generated = builder.run(size=1)[0]
    np.testing.assert_array_equal(templates[0].numbers, generated.numbers)
    np.testing.assert_array_equal(templates[0].get_tags(), generated.get_tags())
    for key in ('is_substrate', 'is_buffer'):
        np.testing.assert_array_equal(templates[0].arrays[key], generated.arrays[key])
    np.testing.assert_array_equal(templates[0].pbc, generated.pbc)
    np.testing.assert_array_equal(templates[0].cell, generated.cell)


@pytest.mark.parametrize('sort_tags', [False, True])
@pytest.mark.parametrize('sort_counts', [False, True])
def test_all_compositions_and_substrates_are_returned(sort_tags, sort_counts):
    substrates = [Atoms('Pt', tags=[10], cell=[length] * 3, pbc=True) for length in [10, 20]]
    builder = RandomStructureImprovedModifier(
        composition={'Cu': '0:1', 'H2O': '1:2'}, substrates=substrates,
        region={'method': 'sphere', 'origin': [5, 5, 5], 'radius': 3},
        sort_by_tags=sort_tags, sort_by_natoms_per_type=sort_counts)
    templates = builder.build_templates()
    assert len(templates) == 8
    assert {(atoms.get_chemical_formula(), atoms.cell[0, 0]) for atoms in templates} == {
        (formula, length) for formula in ['H2OPt', 'H4O2Pt', 'H2CuOPt', 'H4CuO2Pt'] for length in [10, 20]}
    # Calls return independent structures, without mutating the configured substrates.
    templates[0].numbers[0] = 1
    assert all(78 in atoms.numbers for atoms in builder.build_templates())
    assert all(atoms.numbers.tolist() == [78] for atoms in substrates)


def test_substrate_override_does_not_change_builder():
    builder = RandomStructureImprovedModifier(composition={'Cu': 1}, box=[10] * 3)
    override = Atoms('Pt', tags=[10], cell=[20] * 3, pbc=False)
    template = builder.build_templates(substrates=[override])[0]
    assert builder.substrates is None
    assert template.get_chemical_formula() == 'CuPt'
    np.testing.assert_array_equal(template.pbc, override.pbc)
    np.testing.assert_array_equal(template.cell, override.cell)
