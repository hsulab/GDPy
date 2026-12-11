import pytest
from ase import Atoms

from gdpx.exploration.population.construction import ConstructionSpace


def substrate():
    return Atoms("Cu2", cell=[10]*3, pbc=True)


@pytest.mark.parametrize('tags', [None, [0, 0]])
def test_substrate_accepts_missing_or_zero_tags(tags):
    atoms = substrate()
    atoms.set_tags(tags)
    original = atoms.copy()
    space = ConstructionSpace({'substrate': atoms}, True)
    assert space.substrate.get_tags().tolist() == [0, 0]
    assert atoms.has('tags') == original.has('tags')


@pytest.mark.parametrize('tags', [[1, 0], [-1, 0], [1, 2]])
def test_substrate_rejects_nonzero_tags(tags):
    atoms = substrate()
    atoms.set_tags(tags)
    with pytest.raises(ValueError, match='nonzero tags at atom indices'):
        ConstructionSpace({'substrate': atoms}, True)
