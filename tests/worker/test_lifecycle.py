from gdpx.execution import Runtime
from gdpx.execution.workers.drive import DriverBasedWorker, render_concurrent_task_commands
from gdpx.execution.workers.single import SingleWorker
from gdpx.providers import ComponentConfig, DispatchConfig, RuntimeConfig
from gdpx.providers.specs import PotentialSpec
from gdpx.utils.archive import ZSTD_ARCHIVE_NAME
import pytest
from ase import Atoms


def _runtime(driver, scheduler, *, worker="batch"):
    config = RuntimeConfig(
        potential=ComponentConfig("test"),
        executor=ComponentConfig("test", "run"),
        dispatch=DispatchConfig(worker=worker),
    )
    return Runtime(
        potential=PotentialSpec("test", {}),
        materialization=None,
        executor=driver,
        modifiers=(),
        config=config,
        scheduler=scheduler,
    )


def _create_computation_dirs(worker, tmp_path):
    for job in worker.job_store.get_running():
        for workdir in job.wdir_names:
            (tmp_path / workdir).mkdir(parents=True, exist_ok=True)


@pytest.mark.parametrize("share_wdir", [False, True])
@pytest.mark.parametrize("only_empty", [False, True])
def test_empty_candidates_are_skipped_and_retrievable_after_restart(
    mock_sched, fake_driver, fake_structure, tmp_path, monkeypatch, caplog,
    share_wdir, only_empty,
):
    attempted = []
    saved = {}

    def run(atoms, **kwargs):
        assert len(atoms) > 0, "Empty structures must never reach the backend"
        attempted.append(float(atoms.positions[0, 0]))
        saved[fake_driver.directory] = atoms.copy()
        fake_driver.directory.mkdir(parents=True, exist_ok=True)

    def trajectory(**kwargs):
        assert fake_driver.directory.name != "cand1"
        return [saved[fake_driver.directory].copy()]

    monkeypatch.setattr(fake_driver, "run", run)
    monkeypatch.setattr(fake_driver, "read_trajectory", trajectory)
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path, batchsize=3)
    worker._share_wdir = share_wdir
    before, after = fake_structure.copy(), fake_structure.copy()
    after.positions[:, 0] += 1.0
    frames = [Atoms()] if only_empty else [before, Atoms(), after]
    worker.run(frames)
    for submitted in mock_sched.submitted_jobs:
        submitted["func"]()
    assert attempted == ([] if only_empty else [0.0, 1.0])
    skipped_dir = tmp_path / ("cand0" if share_wdir else ".") if only_empty else tmp_path / "cand1"
    assert (skipped_dir / "gdp-skip.json").is_file()
    assert not (skipped_dir / "traj.xyz").exists()
    assert "zero atoms; no calculation performed" in caplog.text

    def converged():
        assert fake_driver.directory != skipped_dir
        return True

    monkeypatch.setattr(fake_driver, "read_convergence", converged)
    restarted = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path, batchsize=3)
    restarted._share_wdir = share_wdir
    mock_sched.finish()
    restarted.inspect(resubmit=True)
    assert len(mock_sched.submitted_jobs) == 1
    results = restarted.retrieve()
    assert len(results) == (0 if only_empty else 2)
    assert len(restarted.job_store.get_retrieved()) == 1
    if not only_empty:
        assert [traj[-1].info["wdir"] for traj in results] == ["cand0", "cand2"]


def test_runtime_worker_creates_jobs(mock_sched, fake_driver, fake_structure, tmp_path):
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path, batchsize=2)
    worker.run([fake_structure] * 5)
    assert mock_sched.submit_count > 0
    assert len(worker.job_store.get_running()) == mock_sched.submit_count


def test_concurrent_shell_loop_runs_all_tasks_and_aggregates_failures(tmp_path):
    import subprocess

    output = tmp_path / "tasks"
    command = f'printf "%s\\n" "$task" >> {output}; test "$task" != 2'
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/bash\n" + render_concurrent_task_commands(command, 7, 3))

    result = subprocess.run(["bash", str(script)], check=False)

    assert result.returncode == 1
    assert sorted(map(int, output.read_text().splitlines())) == list(range(7))


def test_attempt_zero_job_is_launched_again(mock_sched, fake_driver, fake_structure, tmp_path):
    import pytest
    from gdpx.execution.schedulers.scheduler import JobSubmissionError

    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    submit = mock_sched.submit

    def fail_submission(func_to_execute=None):
        raise JobSubmissionError(mock_sched.script, "QOSMaxSubmitJobPerUserLimit", 1)

    mock_sched.submit = fail_submission
    with pytest.raises(JobSubmissionError, match="QOSMaxSubmitJobPerUserLimit"):
        worker.run([fake_structure])
    assert worker.job_store.get_running()[0].attempt == 0

    mock_sched.submit = submit
    worker.run([fake_structure])

    assert mock_sched.submit_count == 1
    assert worker.job_store.get_running()[0].attempt == 1


def test_runtime_worker_marks_finished(mock_sched, fake_driver, fake_structure, tmp_path):
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.run([fake_structure])
    _create_computation_dirs(worker, tmp_path)
    mock_sched.finish(True)
    worker.inspect(resubmit=False)
    assert len(worker.job_store.get_finished()) == 1


def test_submission_limit_counts_unsubmitted_batches_and_reuses_accepted_jobs(
    mock_sched, fake_driver, fake_structure, tmp_path,
):
    import pytest
    from gdpx.execution.schedulers.scheduler import JobSubmissionError

    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path, batchsize=2)
    submit = mock_sched.submit

    def reject_after_first(func_to_execute=None):
        if mock_sched.submit_count == 1:
            raise JobSubmissionError(mock_sched.script, 'QOSMaxSubmitJobPerUserLimit', 1)
        return submit(func_to_execute=func_to_execute)

    mock_sched.submit = reject_after_first
    with pytest.raises(JobSubmissionError) as caught:
        worker.run([fake_structure] * 5)
    assert caught.value.remaining_jobs == 2
    assert mock_sched.submit_count == 1
    assert sorted(job.attempt for job in worker.job_store.get_queued()) == [0, 1]
    mock_sched.submit = submit
    worker.run([fake_structure] * 5)
    assert mock_sched.submit_count == 3
    assert [job.attempt for job in worker.job_store.get_queued()] == [1, 1, 1]


def test_runtime_worker_retrieves_and_archives(mock_sched, fake_driver, fake_structure, tmp_path, monkeypatch):
    monkeypatch.setattr(fake_driver, "read_trajectory", lambda **kwargs: [fake_structure.copy()])
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.run([fake_structure])
    _create_computation_dirs(worker, tmp_path)
    output_path = tmp_path / "output.txt"
    output_path.write_text("finished")
    mock_sched.finish(True)
    assert isinstance(worker.retrieve(use_archive=True), list)
    assert (tmp_path / ZSTD_ARCHIVE_NAME).is_file()


def test_single_worker_and_conversion(mock_sched, fake_driver, fake_structure, tmp_path):
    runtime = _runtime(fake_driver, mock_sched, worker="single")
    batch_worker = DriverBasedWorker(runtime, directory=tmp_path)
    worker = SingleWorker.from_a_worker(batch_worker)
    assert isinstance(worker, DriverBasedWorker)
    worker.run([fake_structure])
    assert len(worker.job_store.get_running()) == 1


def test_runtime_config_is_the_only_serialized_worker_input(mock_sched, fake_driver, tmp_path):
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    serialized = worker.as_dict()
    assert serialized["schema_version"] == 4
    assert "potter" not in serialized
    assert "driver" not in serialized


def test_metadata_layout_resume_and_resubmit(mock_sched, fake_driver, fake_structure, tmp_path, monkeypatch):
    monkeypatch.setattr(fake_driver, "read_trajectory", lambda **kwargs: [fake_structure.copy()])
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.run([fake_structure])
    metadata = tmp_path / "_meta"
    assert set(p.name for p in tmp_path.iterdir()) == {"_meta"}
    assert worker.job_store.path == metadata / "status.json"
    metadata_files = {path.name for path in metadata.glob("*.json")}
    assert {"manifest.json", "status.json"}.issubset(metadata_files)
    assert len([name for name in metadata_files if name == "structures.json"]) == 1
    assert len(worker.metadata.inputs.read()["jobs"]) == 1
    assert len(worker.metadata.inputs.read()["structures"]) == 1
    original = worker.job_store.get_running()[0]

    restarted = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    restarted.run([fake_structure])
    assert mock_sched.submit_count == 1
    # A restarted worker reconstructs a missing script before resubmission.
    mock_sched.script.unlink()
    mock_sched.finish()
    monkeypatch.setattr(fake_driver, "read_convergence", lambda: False)
    restarted.inspect(resubmit=True)
    record = restarted.job_store.get_running()[0]
    assert record.uid == original.uid
    assert record.attempt == 2
    assert mock_sched.script.parent == metadata / "jobs"
    assert mock_sched.script.exists()
    assert "cd ../.. && gdp" in mock_sched.user_commands
    _create_computation_dirs(restarted, tmp_path)
    monkeypatch.setattr(fake_driver, "read_convergence", lambda: True)
    restarted.inspect()
    restarted.retrieve()
    assert len(restarted.job_store.get_retrieved()) == 1


def test_generated_driver_script_launches_from_worker_root(mock_sched, fake_driver, fake_structure, tmp_path):
    import subprocess

    from gdpx.execution.schedulers.slurm import SlurmScheduler
    mock_sched = SlurmScheduler(is_dry_run=True)
    root = tmp_path / "run with spaces"
    mock_sched.environs = 'gdp() { pwd > launch-cwd; printf "%s\\n" "$@" > launch-args; }'
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=root)
    worker.run([fake_structure])
    subprocess.run(["bash", str(mock_sched.script)], cwd=mock_sched.script.parent, check=True)
    assert (root / "launch-cwd").read_text().strip() == str(root)
    args = (root / "launch-args").read_text().splitlines()
    assert args[:4] == ["--log=", "compute", "run", "--job"]
    assert args[4] in worker.metadata.inputs.read()["jobs"]


def test_legacy_driver_layout_is_not_overwritten(mock_sched, fake_driver, tmp_path):
    import pytest

    legacy = tmp_path / "_mock_jobs.json"
    legacy.write_text('{"_default": {}}')
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    with pytest.raises(RuntimeError, match="Legacy driver worker layout"):
        worker.inspect()
    assert legacy.read_text() == '{"_default": {}}'
    assert not (tmp_path / "_meta").exists()


def test_single_rewind_uses_metadata_store(mock_sched, fake_driver, fake_structure, tmp_path):
    worker = SingleWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.wdir_name = "cand2"
    worker.run([fake_structure])
    assert len(worker.job_store) == 1
    worker.rewind_to_step(1)
    assert len(worker.job_store) == 0
    assert not (tmp_path / "_mock_jobs.json").exists()


def test_scheduler_change_rejected(mock_sched, fake_driver, fake_structure, tmp_path):
    import pytest
    from gdpx.execution.schedulers.direct import DirectScheduler

    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.run([fake_structure])
    before = worker.job_store.path.read_bytes()
    worker.scheduler = DirectScheduler()
    with pytest.raises(ValueError, match="provider changed"):
        worker.inspect()
    assert (tmp_path / "_meta" / "status.json").read_bytes() == before


def test_remote_driver_sync_preserves_jobs_and_updates_cache(tmp_path):
    import shutil
    from pathlib import Path
    from types import SimpleNamespace
    from gdpx.execution.schedulers.direct import DirectScheduler
    from gdpx.execution.schedulers.remote import SshTransport

    local = tmp_path / "local"
    remote = tmp_path / "remote" / "job"
    for root in (local, remote):
        (root / "_meta").mkdir(parents=True)
        (root / "cand0").mkdir()
    (local / "_meta" / "_scheduler.json").write_text("local jobs")
    (remote / "_meta" / "_scheduler.json").write_text("stale remote jobs")
    (remote / "_meta" / "test_cache.xyz").write_text("cached results")
    (local / "cand0" / "obsolete").write_text("old")
    (remote / "cand0" / "result").write_text("new")

    class Sftp:
        def listdir_attr(self, directory):
            return [SimpleNamespace(filename=p.name, st_mode=p.stat().st_mode)
                    for p in Path(directory).iterdir()]
        def lstat(self, path):
            return Path(path).stat()
        stat = lstat
        def get(self, source, destination):
            shutil.copyfile(source, destination)
        def close(self):
            pass

    transport = SshTransport(DirectScheduler(), "test", str(remote.parent))
    transport.local_root = local
    transport.script = local / "_meta" / "run.script"
    transport.job_name = "job"
    transport._client = lambda: SimpleNamespace(open_sftp=lambda: Sftp(), close=lambda: None)
    transport.sync(["cand0"])
    assert (local / "_meta" / "_scheduler.json").read_text() == "local jobs"
    assert (local / "_meta" / "test_cache.xyz").read_text() == "cached results"
    assert (local / "cand0" / "result").read_text() == "new"
    assert not (local / "cand0" / "obsolete").exists()


def test_runtime_and_seed_changes_do_not_reuse_jobs(mock_sched, fake_driver, fake_structure, tmp_path):
    import pytest

    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.run([fake_structure], rng_states=[123])
    record = worker.job_store.get_running()[0]
    assert len(record.structure_digest) == 64
    assert len(record.job_digest) == 64
    assert not record.md5
    before = worker.job_store.path.read_bytes()
    with pytest.raises(ValueError, match="Calculation set conflict"):
        worker.run([fake_structure], rng_states=[124])
    worker._share_wdir = True
    with pytest.raises(ValueError, match="Calculation set conflict"):
        worker.run([fake_structure], rng_states=[123])
    assert worker.job_store.path.read_bytes() == before
    assert mock_sched.submit_count == 1


def test_resubmit_uses_exact_saved_batch_and_rng_state(mock_sched, fake_driver, fake_structure, tmp_path):
    import numpy as np

    state = np.random.default_rng(765).bit_generator.state
    worker = SingleWorker(_runtime(fake_driver, mock_sched, worker="single"), directory=tmp_path)
    worker.wdir_name = "cand7"
    worker.run([fake_structure], rng_states=[state])
    restarted = SingleWorker(_runtime(fake_driver, mock_sched, worker="single"), directory=tmp_path)
    mock_sched.finish()
    restarted.inspect(resubmit=True)
    arguments = mock_sched.submitted_jobs[-1]["func"].keywords
    assert arguments["rng_states"] == [state]
    assert arguments["computation_dirnames"] == ["cand7"]
    assert mock_sched.submit_count == 2


def test_same_structure_in_different_single_workdirs_is_rejected(
        mock_sched, fake_driver, fake_structure, tmp_path):
    import pytest
    worker = SingleWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    worker.wdir_name = "cand0"
    worker.run([fake_structure])
    before = worker.metadata.inputs.path.read_bytes()
    worker.wdir_name = "cand1"
    with pytest.raises(ValueError, match="wdir_names changed"):
        worker.run([fake_structure])
    assert worker.metadata.inputs.path.read_bytes() == before
    assert len(worker.job_store.get_running()) == 1


def test_legacy_md5_records_rejected_without_modification(mock_sched, fake_driver, tmp_path):
    import json
    import pytest

    metadata = tmp_path / "_meta"
    metadata.mkdir()
    path = metadata / "_scheduler.json"
    content = json.dumps({"_default": {"1": {"md5": "a" * 32, "queued": True}}})
    path.write_text(content)
    worker = DriverBasedWorker(_runtime(fake_driver, mock_sched), directory=tmp_path)
    with pytest.raises(ValueError, match="Legacy driver metadata"):
        worker.inspect()
    assert path.read_text() == content
