"""Relaxed identities, history, acceptance and recovery for changing bonds."""

import copy

import ase.db
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from gdpx.exploration.basin_hopping.chain import run_hopping_rounds
from gdpx.exploration.basin_hopping.engine import canonical_candidates_from_worker_results
from gdpx.exploration.generation import EvaluationStatus
from gdpx.sampling import parse_operators
from gdpx.utils.atoms_tags import get_tags_per_species


def water():
    frame = Atoms("OOHH", positions=[[5, 5, 3], [5, 5, 5], [6, 5, 5], [5, 6, 5]],
                  tags=[0, 1, 1, 1], cell=[20]*3, pbc=True)
    frame.set_constraint(FixAtoms(indices=[0, 1]))
    frame.info["confid"] = 42
    frame.calc = SinglePointCalculator(frame, energy=0., forces=np.zeros((4, 3)))
    return frame


def operators(**settings):
    params = dict(method="bond_break", particles=["H"], bond=["O", "H"])
    if settings.get("method", "bond_break") == "bond_break":
        params.update(particles=["H2O"], detach={"fragment": "H"})
    params.update(settings)
    if params["method"] == "bond_break":
        params["detach"] = dict(params["detach"])
        params["detach"].setdefault("bond", params.pop("bond", None))
    if params["method"] == "bond_form":
        params.pop("bond", None)
        params.setdefault("attach", {"group": "symbol O"})
    ops, _ = parse_operators([params])
    for op in ops:
        op._print = op._debug = lambda *args: None
    return ops


class Worker:
    def __init__(self, energy=0., pending=False, relax=None):
        self.energy, self.pending, self.relax = energy, pending, relax

    def run(self, frames):
        self.results = []
        for frame in frames:
            result = frame.copy()
            if self.relax == "recombine" and "bond_change" in frame.info:
                moved = frame.info["bond_change"]["pair"][1]
                result.positions[moved] = water().positions[moved]
            elif self.relax == "split":
                result.positions[2] = [7.5, 5, 5]
            # Deliberately lose tags, constraints and provenance on evaluation.
            result.set_tags(0)
            result.set_constraint()
            result.info = {"confid": frame.info["confid"]}
            result.calc = SinglePointCalculator(result, energy=self.energy, forces=np.zeros((len(result), 3)))
            self.results.append([result])

    def inspect(self, resubmit=False):
        pass

    def get_number_of_running_jobs(self):
        return int(self.pending)

    def retrieve(self, **kwargs):
        return self.results


def run(path, worker, rng=None, ops=None, steps=1):
    ops = operators() if ops is None else ops
    return run_hopping_rounds([water()], worker, ops, [1.]*len(ops), steps,
                              np.random.default_rng(9) if rng is None else rng, path, fragment_detection={"enabled": True})


@pytest.mark.parametrize("energy,accepted", [(0., True), (100., False)])
def test_acceptance_records_final_tags_without_changing_rejected_parent(tmp_path, energy, accepted):
    result = run(tmp_path, Worker(energy), ops=operators(cutoffs=[0., 1.2]))
    assert result.status is EvaluationStatus.FINISHED
    endpoint = result.endpoints[0]
    assert ("HO" in get_tags_per_species(endpoint)) == accepted
    if not accepted:
        np.testing.assert_array_equal(endpoint.positions, water().positions)
        np.testing.assert_array_equal(endpoint.get_tags(), water().get_tags())
    assert len(endpoint.constraints[0].get_indices()) == 2
    rows = list(ase.db.connect(tmp_path / "history.db").select())
    trial = rows[-1]
    assert trial.data["bond_change"]["operation"] == "break"
    assert "HO" in get_tags_per_species(trial.toatoms())
    assert trial.data["fragment_changes"]["bonds"]


def test_relaxation_recombines_proposed_break_and_preserves_history(tmp_path):
    result = run(tmp_path, Worker(relax="recombine"), ops=operators(cutoffs=[0., 1.2]))
    np.testing.assert_array_equal(result.endpoints[0].get_tags(), [0, 1, 1, 1])
    trial = list(ase.db.connect(tmp_path / "history.db").select())[-1]
    assert trial.data["bond_change"]["operation"] == "break"
    assert trial.data["fragment_changes"]["indices"]
    assert "H2O" in get_tags_per_species(trial.toatoms())
    candidate = result.endpoints[0]
    candidate.info["bond_change"] = copy.deepcopy(trial.data["bond_change"])
    canonical_candidates_from_worker_results([candidate], gen_num=1, use_tags=True)
    assert candidate.info["data"]["bond_change"]["operation"] == "break"
    assert candidate.info["identity_stats"]["H2O"] == 1


def test_rotation_trial_also_reconciles_fragments(tmp_path):
    rotate = parse_operators([dict(method="rotate", particles=["H2O"], center="O",
                                   max_angle=45, axis=[0, 0, 1], restraints=[])])[0][0]
    bond = operators()[0]
    result = run_hopping_rounds([water()], Worker(relax="split"), [rotate, bond], [1., 0.], 1,
                                np.random.default_rng(9), tmp_path, fragment_detection={"enabled": True})
    assert "HO" in get_tags_per_species(result.endpoints[0])
    assert "H2O" not in get_tags_per_species(result.endpoints[0])
    assert "bond_change" not in result.endpoints[0].info
    proposal = rotate.propose(result.endpoints[0], np.random.default_rng(3))
    assert not proposal.valid  # The broken water is no longer a rotation target.


def test_pending_resume_matches_positions_tags_history_and_rng(tmp_path):
    expected_rng = np.random.default_rng(9)
    expected = run(tmp_path / "baseline", Worker(), rng=expected_rng, steps=3)
    assert run(tmp_path / "resume", Worker(pending=True), steps=3).status is EvaluationStatus.PENDING
    actual_rng = np.random.default_rng(100)
    actual = run(tmp_path / "resume", Worker(), rng=actual_rng, steps=3)
    np.testing.assert_array_equal(actual.endpoints[0].positions, expected.endpoints[0].positions)
    np.testing.assert_array_equal(actual.endpoints[0].get_tags(), expected.endpoints[0].get_tags())
    assert actual_rng.bit_generator.state == expected_rng.bit_generator.state
    records = []
    for directory in ("baseline", "resume"):
        records.append([row.data for row in ase.db.connect(tmp_path / directory / "history.db").select()])
    assert records[0] == records[1]


def test_pending_resume_accepts_equivalent_normalized_inputs(tmp_path):
    assert run(tmp_path, Worker(pending=True)).status is EvaluationStatus.PENDING
    equivalent = operators(particles=["H2O"], bond="H-O")
    assert run(tmp_path, Worker(), ops=equivalent).status is EvaluationStatus.FINISHED


def test_resume_rejects_checkpoint_without_geometry_version(tmp_path):
    from gdpx.exploration.basin_hopping import chain

    run(tmp_path, Worker(pending=True))
    state_path = tmp_path / "round-000000/state.json"
    state = chain._load(state_path)
    state["context"]["bond_change_settings"][0].pop("version")
    chain._save(state_path, state)
    with pytest.raises(ValueError, match="Incompatible bond_change"):
        run(tmp_path, Worker())


@pytest.mark.parametrize("settings", [
    dict(restraints=[dict(name="geometric", covalent_ratio=[0.8, 1.3])]), dict(cutoffs=[0.8, 2.5]),
    dict(detach={"fragment":"HO"}), dict(bond="O-O"),
])
def test_resume_rejects_changed_or_removed_bond_policy(tmp_path, settings):
    run(tmp_path, Worker(pending=True))
    with pytest.raises(ValueError, match="Incompatible bond_change"):
        run(tmp_path, Worker(), ops=operators(**settings))
    move = parse_operators([dict(method="move", particles=["H"], restraints=[])])[0]
    with pytest.raises(ValueError, match="Incompatible bond_change"):
        run(tmp_path, Worker(), ops=move)


@pytest.mark.parametrize("boundary", ["submission", "commit"])
def test_interruption_with_split_and_merged_tags_replays_exactly(tmp_path, monkeypatch, boundary):
    from gdpx.exploration.basin_hopping import chain
    baseline_rng = np.random.default_rng(9)
    expected = run(tmp_path / "baseline", Worker(relax="recombine"), rng=baseline_rng, steps=3)
    worker = Worker(relax="recombine")
    submit, commit = worker.run, chain._commit
    calls = []
    def fail_submission(frames):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("interrupted submission")
        return submit(frames)
    def fail_commit(directory, step, *args, **kwargs):
        if step == 2:
            raise RuntimeError("interrupted commit")
        return commit(directory, step, *args, **kwargs)
    with monkeypatch.context() as patch:
        if boundary == "submission":
            patch.setattr(worker, "run", fail_submission)
        else:
            patch.setattr(chain, "_commit", fail_commit)
        with pytest.raises(RuntimeError, match="interrupted"):
            run(tmp_path / "resume", worker, steps=3)
    rng = np.random.default_rng(100)
    actual = run(tmp_path / "resume", Worker(relax="recombine"), rng=rng, steps=3)
    np.testing.assert_array_equal(actual.endpoints[0].positions, expected.endpoints[0].positions)
    np.testing.assert_array_equal(actual.endpoints[0].get_tags(), expected.endpoints[0].get_tags())
    assert rng.bit_generator.state == baseline_rng.bit_generator.state


def test_form_history_and_acceptor_group_checkpoint_recovery(tmp_path):
    start = water()
    start.positions[2] = [7.5, 5, 5]
    start.set_tags([0, 1, 2, 1])

    def execute(group, pending=False):
        ops = operators(method="bond_form", particles=["H"], attach={"group": group})
        frame = start.copy()
        frame.calc = SinglePointCalculator(frame, energy=0., forces=np.zeros((len(frame), 3)))
        return run_hopping_rounds([frame], Worker(pending=pending), ops, [1.], 1,
                                  np.random.default_rng(9), tmp_path, fragment_detection={"enabled": True})

    assert execute("index 1", pending=True).status is EvaluationStatus.PENDING
    with pytest.raises(ValueError, match="Incompatible bond_change"):
        execute("index 0")
    result = execute("index 1")
    assert result.status is EvaluationStatus.FINISHED
    np.testing.assert_array_equal(result.endpoints[0].get_tags(), [0, 1, 1, 1])
    event = list(ase.db.connect(tmp_path / "history.db").select())[-1].data["bond_change"]
    assert event["operation"] == "form" and event["pair"] == [1, 2]


def test_changing_operator_kind_requires_a_fresh_checkpoint(tmp_path):
    assert run(tmp_path, Worker(pending=True)).status is EvaluationStatus.PENDING
    with pytest.raises(ValueError, match="Incompatible bond_change"):
        run(tmp_path, Worker(), ops=operators(method="bond_form", particles=["H"]))


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("energy,accepted", [(0., True), (100., False)])
def test_rattle_only_rebuilds_relaxed_fragments_when_enabled(tmp_path, rebuild, energy, accepted):
    ops, probabilities = parse_operators([dict(method="rattle", particles=["H2O"],
        rattle_strength=0.01, rattle_prop=1., restraints=[])])
    result = run_hopping_rounds([water()], Worker(energy, relax="split"), ops, probabilities, 1,
        np.random.default_rng(9), tmp_path, fragment_detection={"enabled": rebuild})
    trial = list(ase.db.connect(tmp_path / "history.db").select())[-1]
    assert ("HO" in get_tags_per_species(trial.toatoms())) == rebuild
    assert ("fragment_changes" in trial.data) == rebuild
    assert ("HO" in get_tags_per_species(result.endpoints[0])) == (rebuild and accepted)
    if not accepted:
        np.testing.assert_array_equal(result.endpoints[0].get_tags(), water().get_tags())


def test_rattle_rebuild_pending_resume_and_setting_change(tmp_path):
    ops, probabilities = parse_operators([dict(method="rattle", particles=["H2O", "HO", "H"],
        rattle_strength=0.01, rattle_prop=1., restraints=[])])
    def execute(path, pending=False, rebuild=True):
        return run_hopping_rounds([water()], Worker(pending=pending, relax="split"),
            ops, probabilities, 2, np.random.default_rng(9), path, fragment_detection={"enabled": rebuild})
    baseline = execute(tmp_path / "baseline")
    path = tmp_path / "resume"
    assert execute(path, pending=True).status is EvaluationStatus.PENDING
    with pytest.raises(ValueError, match="Incompatible fragment_detection"):
        execute(path, rebuild=False)
    resumed = execute(path)
    np.testing.assert_array_equal(resumed.endpoints[0].positions, baseline.endpoints[0].positions)
    np.testing.assert_array_equal(resumed.endpoints[0].get_tags(), baseline.endpoints[0].get_tags())


@pytest.mark.parametrize("settings,split", [
    ({"bond_ratio": 2.7}, False),
    ({"bond_ratio": 2.7, "bond_cutoffs": {"O-H": 1.25}}, True),
])
def test_detection_cutoffs_control_relaxed_tags_and_checkpoint(tmp_path, settings, split):
    ops, probabilities = parse_operators([dict(method="rattle", particles=["H2O"],
        rattle_strength=0.01, rattle_prop=1., restraints=[])])
    detection = dict(enabled=True, **settings)
    def execute(detection, pending=False):
        return run_hopping_rounds([water()], Worker(pending=pending, relax="split"),
            ops, probabilities, 1, np.random.default_rng(9), tmp_path,
            fragment_detection=detection)
    assert execute(detection, pending=True).status is EvaluationStatus.PENDING
    with pytest.raises(ValueError, match="Incompatible fragment_detection"):
        execute(dict(detection, bond_ratio=2.5))
    equivalent = copy.deepcopy(detection)
    if "bond_cutoffs" in equivalent:
        equivalent["bond_cutoffs"] = {"H-O": 1.25}
    result = execute(equivalent)
    assert ("HO" in get_tags_per_species(result.endpoints[0])) == split


def test_rebuilding_respects_active_membership_and_reserved_tags():
    from gdpx.structures.geometry.fragments import FragmentPolicy
    from gdpx.exploration.population.search_space import set_membership, membership
    frame = Atoms("OHHH", positions=[[0, 0, 0], [0.95, 0, 0], [0, 0.95, 0], [8, 0, 0]],
                  tags=[4, 4, 9, 4], cell=[20]*3)
    groups = dict(active=np.array([True, True, False, True]),
                  buffer=np.array([False, False, True, False]))
    frame.set_constraint(FixAtoms(indices=[0]))
    set_membership(frame, groups)
    record = FragmentPolicy().reconcile(frame)
    # Frozen active O is rebuilt; the bonded buffer H is excluded.
    assert frame.get_tags().tolist() == [4, 4, 9, 10]
    assert record["bonds"] == [[0, 1]]
    for key, value in groups.items():
        np.testing.assert_array_equal(membership(frame)[key], value)
    # An old tag shared with an inactive atom cannot be reused inside active.
    frame.set_tags([9, 9, 9, 10])
    FragmentPolicy().reconcile(frame)
    assert frame.get_tags().tolist() == [11, 11, 9, 10]
    # Membership loaded from database metadata has the same scope.
    for key in groups:
        del frame.arrays['gdpx_' + key]
    frame.set_tags([0, 0, 9, 10])
    FragmentPolicy().reconcile(frame)
    assert frame.get_tags().tolist() == [11, 11, 9, 10]


def test_chain_start_does_not_rebuild_tags(tmp_path, monkeypatch):
    from gdpx.structures.geometry.fragments import FragmentPolicy
    calls = []
    original = FragmentPolicy.reconcile
    def counted(self, atoms):
        calls.append(True)
        return original(self, atoms)
    monkeypatch.setattr(FragmentPolicy, 'reconcile', counted)
    ops, probs = parse_operators([dict(method='rattle', particles=['H2O'],
        rattle_strength=0.01, rattle_prop=1., restraints=[])])
    result = run_hopping_rounds([water()], Worker(relax='split'), ops, probs, 1,
        np.random.default_rng(9), tmp_path, fragment_detection={'enabled': True})
    assert len(calls) == 1  # Only the evaluated trial, never the chain start.
    assert 'HO' in get_tags_per_species(result.endpoints[0])


def test_bond_history_and_constraints_survive_without_rebuilding(tmp_path):
    result = run_hopping_rounds([water()], Worker(relax='recombine'), operators(), [1.],
        1, np.random.default_rng(9), tmp_path, fragment_detection={'enabled': False})
    endpoint = result.endpoints[0]
    assert len(endpoint.constraints[0].get_indices()) == 2
    assert 'HO' in get_tags_per_species(endpoint)  # Keep proposal tags, not relaxed connectivity.
    row = list(ase.db.connect(tmp_path / 'history.db').select())[-1]
    assert row.data['bond_change']['operation'] == 'break'
    assert 'fragment_changes' not in row.data
