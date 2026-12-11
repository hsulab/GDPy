"""Restartable BH rounds. Workers own evaluation; BH owns acceptance."""
import copy
import json
import os
import shutil
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass

import ase.db
from ase import Atoms

from gdpx.sampling import select_operator
from gdpx.sampling.geometry import infer_unique_atomic_numbers, prepare_operators
from gdpx.sampling.fragments import BOND_OPERATORS, fragment_policy_for, normalise_fragment_detection
from gdpx.execution.accepted_state import load_accepted_state, save_accepted_state, load_structure, save_structure
from gdpx.execution.checkpoint import save_data, load_data, publish_snapshot, read_snapshot, prune_snapshots
from ..generation import EvaluationStatus


def evaluate_batch(frames, worker, directory, archive=False):
    """Submit an idempotent batch and return ID-matched endpoints, or pending."""
    worker.directory = directory
    worker.run(frames)
    return retrieve_batch([a.info["confid"] for a in frames], worker, archive)


def retrieve_batch(identifiers, worker, archive=False):
    worker.inspect(resubmit=True)
    if worker.get_number_of_running_jobs():
        return None
    expected = set(identifiers)
    if len(expected) != len(identifiers):
        raise ValueError("BH batch candidate IDs must be unique.")
    results = {}
    for trajectory in worker.retrieve(include_retrieved=True, use_archive=archive):
        if not trajectory:
            continue
        atoms = trajectory[-1]
        identifier = atoms.info["confid"]
        if identifier not in expected or identifier in results:
            raise RuntimeError("Worker returned an unexpected or duplicate BH trial ID.")
        results[identifier] = atoms
    if results.keys() != expected:
        return None
    return [results[identifier] for identifier in identifiers]


_save = save_data
_load = load_data
_load_trial = load_structure


@dataclass
class HoppingResult:
    status: EvaluationStatus
    endpoints: list[Atoms]
    extinct: bool = False


def _commit(directory, step, atoms, states, rng, total_steps, context=None):
    staging = directory / f"staging-{step:06d}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for index, frame in enumerate(atoms):
        save_accepted_state(staging / f"accepted-{index:06d}.json", frame, frame.get_potential_energy())
    journal = directory / "events.jsonl"
    with journal.open("r+b" if journal.exists() else "w+b") as stream:
        stream.truncate(context.get("journal_offset", 0))
        stream.seek(0, 2)
        event = dict(step=step, decisions=states[-1] if step else [0] * len(atoms),
                     candidates=context["current_ids"], segments=context["segments"],
                     sources=context["segment_starts"])
        stream.write((json.dumps(event) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
        offset = stream.tell()
    saved_context = dict(context, journal_offset=offset)
    _save(staging / "state.json", dict(version=5, step=step, total_steps=total_steps,
                                      count=len(atoms), rng=rng.bit_generator.state, context=saved_context))
    publish_snapshot(directory, staging, directory / f"round-{step:06d}", "round-")
    context["journal_offset"] = offset
    for pending in directory.glob("pending-*"):
        if int(pending.name.split('-')[1]) <= step:
            shutil.rmtree(pending)


def _read_round(path):
    state = _load(path / "state.json")
    if state.get("version") != 5:
        raise ValueError("Unsupported BH checkpoint version; start a new run.")
    atoms = [load_accepted_state(path / f"accepted-{i:06d}.json") for i in range(state["count"])]
    journal = path.parent / "events.jsonl"
    if journal.stat().st_size < state["context"]["journal_offset"]:
        raise ValueError("Incomplete BH event journal.")
    return state, atoms


def finalize_checkpoints(directory):
    """Keep history and small final metadata after database finalization."""
    if (directory / 'final.json').exists():
        _load(directory / 'final.json')
    elif (directory / 'current.json').exists():
        _, (state, _) = read_snapshot(directory, _read_round)
        _save(directory / 'final.json', state)
    else:
        return
    for pattern in ('round-*', 'pending-*', 'staging-*', 'proposing-*'):
        for path in directory.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path)
    (directory / 'current.json').unlink(missing_ok=True)


def run_hopping_rounds(starts, worker, operators, probabilities, mcsteps, rng, directory,
                       archive=False, record_trial=None, restart_chains=None, random_streams=None, store_history=True,
                       on_progress=None, move_logger=None, fragment_detection=None, validate_candidate=None):
    """Advance a generation through round barriers, returning when work is pending.

    Pending inputs are durable before submission. Live proposals borrow distinct
    chain structures only until worker.run captures the batch; no borrow crosses
    a wait, acceptance decision, or exception boundary. record_trial returns
    whether the evaluated trial is extinct; restart_chains returns independently
    owned starts in terminated-slot order. All named streams are checkpointed
    when a registry is supplied, including replacement-selection randomness.
    Optional on_progress(step, journal_offset, resumed=False) observes only
    published state, including the initial or recovered checkpoint.
    Optional move_logger routes proposal diagnostics and committed outcomes.
    """
    directory.mkdir(parents=True, exist_ok=True)
    fragment_detection = normalise_fragment_detection(fragment_detection)
    fragment_policy = fragment_policy_for(operators, fragment_detection)
    bond_settings = [dict(index=i, version=op.geometry_version, settings=op.as_dict()) for i, op in enumerate(operators)
                     if op.name in BOND_OPERATORS] or None
    proposal_policies = [dict(restraints=op.restraints, connectivity=op.connectivity) for op in operators]
    # Standalone coordinators use an ASE history database. The engine disables
    # this because record_trial already persists structures in candidates.db.
    history = None
    if store_history:
        history = ase.db.connect(directory / 'history.db')
    def history_record(frame, key):
        rows = list(history.select(event_key=key))
        data = {name: copy.deepcopy(frame.info[name]) for name in ("bond_change", "fragment_changes")
                if name in frame.info}
        return rows[0].id if rows else history.write(frame, event_key=key, data=data)

    resumed = (directory / 'current.json').exists()
    if resumed:
        checkpoint, (state, atoms) = read_snapshot(directory, _read_round)
        if validate_candidate is not None:
            for accepted in atoms:
                validate_candidate(accepted, 'BH restored accepted structure', calculation_result=True)
        if state["total_steps"] != mcsteps or state["count"] != len(starts):
            raise ValueError("Incompatible BH round checkpoint; use the original recipe or start a new run.")
        rng.bit_generator.state = state["rng"]
        step, states = state["step"], []
        context = state["context"]
        if normalise_fragment_detection(context.get("fragment_detection")) != fragment_detection:
            raise ValueError("Incompatible fragment_detection checkpoint settings; start a new run.")
        grouping = [getattr(op, "use_fragments", True) for op in operators]
        if context.get("use_fragments", [True] * len(operators)) != grouping:
            raise ValueError("Incompatible use_fragments checkpoint settings; start a new run.")
        if context.get("bond_change_settings") != bond_settings:
            raise ValueError("Incompatible bond_change checkpoint settings; use the original recipe or start a new run.")
        if context.get('proposal_policies') != proposal_policies:
            raise ValueError('Incompatible proposal restraints/connectivity; start a new run.')
        if random_streams is not None:
            random_streams.restore(context["random_states"])
    else:
        if any(directory.glob('round-*')) or any(directory.glob('pending-*')):
            raise ValueError("Legacy BH checkpoint is not supported; start a new run.")
        atoms = list(starts)
        step, states = 0, []
        ids = [history_record(a, f'start:{i}') if history is not None else a.info['confid'] for i, a in enumerate(atoms)]
        context = dict(segments=[0] * len(atoms), segment_starts=[a.info.get("confid") for a in atoms],
                       current_ids=ids, journal_offset=0, terminated=[], exhausted=False,
                       random_states=random_streams.snapshot() if random_streams is not None else {})
        if bond_settings is not None:
            context["bond_change_settings"] = bond_settings
        context["proposal_policies"] = copy.deepcopy(proposal_policies)
        context["fragment_detection"] = fragment_detection
        context["use_fragments"] = [getattr(op, "use_fragments", True) for op in operators]
        _commit(directory, 0, atoms, states, rng, mcsteps, context)
    if move_logger is not None:
        move_logger.write(f"{'resumed' if resumed else 'started'} after committed round {step}")
    prune_snapshots(directory, "round-")
    for pending in directory.glob("pending-*"):
        if int(pending.name.split('-')[1]) <= step:
            shutil.rmtree(pending)
    numbers = infer_unique_atomic_numbers(operators, substrates=atoms)
    for op in operators:
        prepare_operators([op], numbers, getattr(op, "bond_distance_dict", None),
                          getattr(op, "custom_pair_distance_dict", None))

    if on_progress is not None:
        on_progress(step, context["journal_offset"], resumed=resumed)
    if context["exhausted"]:
        return HoppingResult(EvaluationStatus.FINISHED, [], extinct=True)
    for step in range(step + 1, mcsteps + 1):
        pending = directory / f"pending-{step:06d}"
        worker.directory = directory.parent / "evaluations" / f"round-{step:06d}"
        if pending.exists():
            data = _load(pending / "proposal.json")
            if move_logger is not None:
                move_logger.write("reusing pending proposals; no new proposals generated", round=step)
            if data.get("version") != 5:
                raise ValueError("Unsupported BH pending round checkpoint; start a new run.")
            if data.get("bond_change_settings") != bond_settings:
                raise ValueError("Incompatible pending bond_change settings; start a new run.")
            rng.bit_generator.state = data["rng"]
            if random_streams is not None:
                random_streams.restore(data["random_states"])
            trials = [_load_trial(pending / f"trial-{i:06d}.json")
                      for i, entry in enumerate(data["entries"]) if entry["valid"]]
            if trials:
                if validate_candidate is not None:
                    for trial in trials:
                        validate_candidate(trial, 'BH restored proposal')
                worker.run(trials)
        else:
            staging = directory / f"proposing-{step:06d}"
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir()
            entries, trials = [], []
            with ExitStack() as stack:
                for index, accepted in enumerate(atoms):
                    energy = accepted.get_potential_energy()
                    op = select_operator(operators, probabilities, rng)
                    log_context = dict(round=step, chain=index, segment=context['segments'][index],
                                       parent=accepted.info.get('confid', context['current_ids'][index]),
                                       operator=f'{operators.index(op)}:{op.name}')
                    with move_logger.operator(op, **log_context) if move_logger is not None else nullcontext():
                        if move_logger is not None:
                            move_logger.write('proposal begins (uncommitted)', **log_context)
                        proposal = op.propose(accepted, rng)
                        if move_logger is not None:
                            move_logger.write(f'proposal valid={proposal.valid}; diagnostic={proposal.diagnostic}', **log_context)
                    entry = dict(valid=proposal.valid, operator=operators.index(op), energy=energy,
                                 metadata=copy.deepcopy(proposal.metadata), diagnostic=proposal.diagnostic)
                    entries.append(entry)
                    if not proposal.valid:
                        continue
                    stack.enter_context(proposal)
                    if validate_candidate is not None:
                        validate_candidate(accepted, 'BH proposal')
                    proposal.set_info("confid", index)
                    entry["tags"] = accepted.get_tags()
                    from gdpx.structures.roles import role_arrays
                    entry["search_space"] = role_arrays(accepted)
                    save_structure(staging / f"trial-{index:06d}.json", accepted)
                    trials.append(accepted)
                data = dict(version=5, entries=entries, rng=copy.deepcopy(rng.bit_generator.state),
                            random_states=random_streams.snapshot() if random_streams is not None else {})
                if bond_settings is not None:
                    data["bond_change_settings"] = bond_settings
                _save(staging / "proposal.json", data)
                staging.rename(pending)
                if trials:
                    worker.run(trials)
        identifiers = [i for i, entry in enumerate(data["entries"]) if entry["valid"]]
        evaluated = retrieve_batch(identifiers, worker, archive) if identifiers else []
        if evaluated is None:
            if move_logger is not None:
                move_logger.write("waiting for evaluations", round=step)
            return HoppingResult(EvaluationStatus.PENDING, [])
        results = {a.info["confid"]: a for a in evaluated}
        decisions, terminated = [], []
        log_outcomes = []
        log_contexts = [dict(round=step, chain=i, segment=context['segments'][i],
                             parent=atoms[i].info.get('confid', context['current_ids'][i]),
                             operator=f"{entry['operator']}:{operators[entry['operator']].name}")
                        for i, entry in enumerate(data['entries'])] if move_logger is not None else []
        for index, entry in enumerate(data["entries"]):
            if not entry["valid"]:
                decisions.append(2)
                if move_logger is not None:
                    log_outcomes.append("invalid proposal; no evaluation")
                continue
            trial = results[index]
            if fragment_policy is not None or operators[entry["operator"]].name in BOND_OPERATORS:
                if len(trial) != len(atoms[index]) or (trial.numbers != atoms[index].numbers).any():
                    raise ValueError("Fragment reconciliation requires workers to preserve atom order and composition.")
                trial.set_constraint(atoms[index].constraints)
            trial.set_tags(entry["tags"])
            if entry.get("search_space") is not None:
                from gdpx.structures.roles import set_roles
                roles = entry['search_space']
                if 'is_substrate' not in roles:
                    raise ValueError('Legacy BH roles; migrate seeds and start a new search directory.')
                set_roles(trial, roles['is_substrate'], roles['is_buffer'])
            if validate_candidate is not None:
                validate_candidate(trial, 'BH relaxed proposal', calculation_result=True)
            trial.info.pop("bond_change", None)
            if "bond_change" in entry["metadata"]:
                trial.info["bond_change"] = copy.deepcopy(entry["metadata"]["bond_change"])
            if fragment_policy is not None:
                fragment_policy.reconcile(trial)
            trial_energy = trial.get_potential_energy()
            accepted = operators[entry["operator"]].acceptance.accept(
                entry["metadata"], entry["energy"], trial_energy, rng)
            extinct = False
            if record_trial is not None:
                extinct = record_trial(step, index, trial, accepted, atoms[index].info["confid"],
                                       context["segments"][index], context["segment_starts"][index])
            identifier = history_record(trial, f"trial:{step}:{index}") if history is not None else trial.info["confid"]
            if move_logger is not None:
                log_outcomes.append(f"{'accepted' if accepted else 'rejected'}; candidate={identifier}; "
                                    f"previous energy [eV]={entry['energy']:.8g}; trial energy [eV]={trial_energy:.8g}; "
                                    f"extinct={bool(extinct)}")
            if accepted and extinct:
                decisions.append(3)  # Termination; never propose from this trial.
                terminated.append(index)
            else:
                decisions.append(0 if accepted else 1)
                if accepted:
                    atoms[index] = trial
                    context["current_ids"][index] = identifier
        # Refresh only after every result has been recorded so selection sees
        # the same complete round, independent of retrieval or ingestion order.
        context["terminated"] = terminated
        if terminated and step < mcsteps:
            replacements = restart_chains(terminated, step) if restart_chains is not None else []
            if not replacements:
                context["exhausted"] = True
            else:
                if len(replacements) != len(terminated):
                    raise RuntimeError("BH restart must replace every terminated chain.")
                for index, replacement in zip(terminated, replacements):
                    atoms[index] = replacement
                    context["current_ids"][index] = (history_record(replacement, f"restart:{step}:{index}") if history is not None
                                                     else replacement.info["confid"])
                    context["segments"][index] += 1
                    context["segment_starts"][index] = replacement.info["confid"]
                    decisions[index] = 4
                context["terminated"] = []
        states = [decisions]
        context["random_states"] = random_streams.snapshot() if random_streams is not None else {}
        _commit(directory, step, atoms, states, rng, mcsteps, context)
        if move_logger is not None:
            for index, outcome in enumerate(log_outcomes):
                if decisions[index] == 4:
                    outcome += f"; restart candidate={context['current_ids'][index]}; next segment={context['segments'][index]}"
                elif decisions[index] == 3:
                    outcome += "; chain terminated"
                move_logger.write('committed: ' + outcome, **log_contexts[index])
        if on_progress is not None:
            on_progress(step, context["journal_offset"])
        if context["exhausted"]:
            return HoppingResult(EvaluationStatus.FINISHED, [], extinct=True)
    return HoppingResult(EvaluationStatus.FINISHED,
                         [a for i, a in enumerate(atoms) if i not in context["terminated"]])
