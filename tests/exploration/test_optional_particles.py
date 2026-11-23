"""Omitted geometric species filters follow resolved search scope."""
import numpy as np
import pytest
from ase import Atoms
from gdpx.sampling import parse_operators
from gdpx.sampling.geometry import prepare_operators, infer_unique_atomic_numbers
from gdpx.exploration.population.search_space import SearchSpace


@pytest.mark.parametrize('method,extra', [('rattle', {'rattle_prop': 1.}),
    ('move', {}), ('rotate', {}), ('bounce', {'direction': '+z'})])
@pytest.mark.parametrize('group', [None, 'buffer', 'active or buffer'])
def test_omitted_particles_matches_all_species_and_preserves_scope(method, extra, group):
    seed = Atoms('OHHCuCuCu', positions=[[5,5,5],[6,5,5],[5,6,5],
        [10,10,5],[15,15,5],[20,20,5]], tags=[1,1,1,2,0,0], cell=[30]*3, pbc=True)
    policy = SearchSpace({'buffer': 'index 4'})
    configs = [dict(method=method, group=group, skip_distance_check=True, **extra),
               dict(method=method, group=group, skip_distance_check=True,
                    particles=['Cu'] if method == 'bounce' else ['H2O', 'Cu'], **extra)]
    results = []
    for config in configs:
        op = parse_operators([config])[0][0]
        op.search_space = policy
        frame = seed.copy()
        selected = policy.select(frame, group, movable=True)
        prepare_operators([op], infer_unique_atomic_numbers([op], substrates=[frame]))
        # Null filters survive serialized reconstruction.
        assert parse_operators([op.as_dict()])[0][0].particles == op.particles
        proposal = op.propose(frame, np.random.default_rng(9))
        excluded = sorted(set(range(len(frame))) - set(selected))
        np.testing.assert_array_equal(frame.positions[excluded], seed.positions[excluded])
        results.append((proposal.valid, frame.positions.copy()))
        if not proposal.closed:
            proposal.rollback()
        np.testing.assert_array_equal(frame.positions, seed.positions)
    assert results[0][0] == results[1][0]
    np.testing.assert_array_equal(results[0][1], results[1][1])


@pytest.mark.parametrize('kind', ['atom', 'molecule'])
def test_bh_accepts_omitted_species_with_either_search_kind(kind):
    from pathlib import Path
    import yaml
    from gdpx.exploration.factory import create_exploration
    config = yaml.safe_load((Path(__file__).resolve().parents[2] /
        'examples/global_optimisation/basin_hopping/cu8.yaml').read_text())
    config['system']['search_units'] = {'kind': kind}
    config['strategy']['operators'] = [{'method': 'rattle'}]
    engine = create_exploration(config)
    assert engine.operators[0].particles is None
    assert engine.operators[0].use_fragments == (kind == 'molecule')
