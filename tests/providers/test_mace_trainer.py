from pathlib import Path
import shlex
import json

import pytest
import yaml

from gdpx.providers.mace.trainer import MaceTrainer
from gdpx.providers.mace.data import MaceDataloader


def test_constructor_and_roundtrip(tmp_path):
    t = MaceTrainer({}, directory=tmp_path, train_epochs=10, print_epochs=2, random_seed=7)
    assert t.directory == tmp_path
    assert t.print_epochs == 2
    assert t.train_epochs == 10
    assert t.command == "mace_run_train"
    params = t.as_dict()
    params.pop("name")
    clone = MaceTrainer(**params)
    assert clone.train_batches == t.train_batches
    assert clone.random_seed == 7


def test_current_mace_parser_and_explicit_device(tmp_path):
    pytest.importorskip("mace")
    from mace.tools.arg_parser import build_default_arg_parser
    t = MaceTrainer({"name": "test", "device": "cuda", "compute_stress": True,
                     "compute_forces": False, "pair_repulsion": True,
                     "ema": True, "restart_latest": False,
                     "hidden_irreps": "128x0e + 128x1o", "E0s": {1: -1.0, 8: -2.0}},
                    directory=tmp_path, random_seed=3, train_epochs=10)
    d = MaceDataloader(tmp_path / "train.xyz", tmp_path / "valid.xyz", 16)
    command = t._train_from_the_restart(d, None)
    args = build_default_arg_parser().parse_args(shlex.split(command)[1:])
    cached = (tmp_path / "mace.json").read_text()
    assert cached == json.dumps(json.loads(cached), indent=2) + "\n"
    assert not (tmp_path / "mace.yaml").exists()
    import ast
    assert ast.literal_eval(args.E0s) == {1: -1.0, 8: -2.0}
    assert args.compute_stress is True
    assert args.compute_forces is False
    assert args.pair_repulsion is True
    assert args.restart_latest is False
    assert args.device == "cuda"
    assert args.batch_size == 16
    assert args.max_num_epochs == 10


def test_multiple_checkpoints_and_stage_two_export(tmp_path):
    t = MaceTrainer({"name": "model-with-hyphen", "device": "cpu", "swa": True,
                     "start_swa": 2}, directory=tmp_path, train_epochs=10, random_seed=4)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    for epoch in (1, 3):
        (ck / f"model-with-hyphen_run-8_epoch-{epoch}.pt").touch()
    d = MaceDataloader(tmp_path / "train.xyz", tmp_path / "valid.xyz", 1)
    t._train_from_the_restart(d, None)
    assert json.loads((tmp_path / "mace.json").read_text())["seed"] == 8
    with pytest.raises(FileNotFoundError):
        t.freeze()
    model = tmp_path / "model-with-hyphen_stagetwo.model"
    model.touch()
    assert t.freeze() == model


def test_convergence_multiple_logs(tmp_path):
    t = MaceTrainer({}, directory=tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run-1.log").write_text("interrupted\n")
    (logs / "run-2.log").write_text("INFO: Done\n")
    import os
    os.utime(logs / "run-1.log", (1, 1))
    os.utime(logs / "run-2.log", (2, 2))
    assert t.read_convergence()


def test_export_raw_forces_and_missing_stress(tmp_path):
    import numpy as np
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    a = Atoms("HH", positions=[[0, 0, 0], [0, 0, 1]])
    forces = np.ones((2, 3))
    a.calc = SinglePointCalculator(a, energy=1.0, forces=forces)
    a.set_constraint(FixAtoms(indices=[0]))
    t = MaceTrainer({}, directory=tmp_path)
    exported = list(t._export_frames([a]))[0]
    np.testing.assert_equal(exported.arrays["REF_forces"], forces)
    assert exported.info["REF_energy"] == 1.0
    assert exported.info["config_stress_weight"] == 0.0
    assert "REF_stress" not in exported.info
    assert a.constraints  # The source dataset is unchanged.
    write(tmp_path / "export.xyz", [exported])
    restored = read(tmp_path / "export.xyz")
    np.testing.assert_equal(restored.arrays["REF_forces"], forces)
    assert restored.info["config_stress_weight"] == 0.0


def test_xyz_serialization_preserves_seed_and_keys(tmp_path):
    from gdpx.data.loaders.dataset import XyzDataloader
    from gdpx.data.loaders.factory import create_dataloader
    d = XyzDataloader(tmp_path, random_seed=1112, prop_keys=[("energy", "free_energy")])
    d.rng.random(5)
    clone = create_dataloader(d.as_dict())
    assert clone.init_random_seed == 1112
    assert clone.prop_keys == d.prop_keys
    assert clone.rng.random() == XyzDataloader(tmp_path, random_seed=1112).rng.random()


def test_mace_cli_preserves_directory_dataset(monkeypatch, tmp_path):
    from gdpx.cli.train import run_trainer
    from gdpx.data.loaders.dataset import XyzDataloader
    received = []
    monkeypatch.setattr(MaceTrainer, "train", lambda self, dataset, **kw: received.append(dataset))
    monkeypatch.setattr(MaceTrainer, "freeze", lambda self: None)
    config = {"trainer": {"provider": "mace", "parameters": {"config": {}}},
              "dataset": {"name": "xyz", "dataset_path": str(tmp_path), "random_seed": 1112}}
    path = tmp_path / "trainer.yaml"
    path.write_text(yaml.safe_dump(config))
    run_trainer(path, tmp_path)
    assert isinstance(received[0], XyzDataloader)
    assert received[0].init_random_seed == 1112


def _xyz_dataset(tmp_path, ratio):
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from gdpx.data.loaders.dataset import XyzDataloader
    system = tmp_path / "data" / "tiny-H2-molecule"
    system.mkdir(parents=True)
    frames = []
    for i in range(4):
        a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7 + i * 0.01]])
        a.info["frame_id"] = i
        a.calc = SinglePointCalculator(a, energy=float(i), forces=np.zeros((2, 3)))
        frames.append(a)
    write(system / "frames.xyz", frames)
    return XyzDataloader(system.parent, train_ratio=ratio, batchsize=2, random_seed=1)


def test_all_training_uses_one_frame_validation_and_no_test(tmp_path):
    from ase.io import read
    from gdpx.data.loaders.factory import create_dataloader
    from mace.tools.arg_parser import build_default_arg_parser
    t = MaceTrainer({"device": "cpu"}, directory=tmp_path / "shared", random_seed=1)
    d = t._prepare_dataset(_xyz_dataset(tmp_path, 1.0))
    train = read(d.train_file, ":")
    valid = read(d.valid_file, ":")
    assert [a.info["frame_id"] for a in train] == [0, 1, 2, 3]
    assert len(valid) == 1 and valid[0].info["frame_id"] == 0
    assert d.test_file.stat().st_size == 0
    clone = create_dataloader(d.as_dict())
    assert clone.valid_file == d.valid_file
    worker = MaceTrainer({"device": "cpu"}, directory=tmp_path / "m0", random_seed=2)
    command = worker._train_from_the_restart(clone, None)
    c = json.loads((worker.directory / "mace.json").read_text())
    assert "test_file" not in c
    assert c["valid_file"] == str(d.valid_file)
    args = build_default_arg_parser().parse_args(shlex.split(command)[1:])
    assert args.test_file is None


def test_nonempty_split_preserves_existing_validation(tmp_path):
    from ase.io import read
    t = MaceTrainer({}, directory=tmp_path / "out")
    d = t._prepare_dataset(_xyz_dataset(tmp_path, 0.5))
    assert len(read(d.train_file, ":")) == 2
    assert len(read(d.test_file, ":")) == 2
    assert d.valid_file == d.test_file
    assert t._update_config(d)["test_file"] == str(d.test_file)


def test_empty_training_cannot_supply_monitoring_frame(tmp_path):
    (tmp_path / "train.xyz").touch()
    (tmp_path / "test.xyz").touch()
    d = MaceDataloader(tmp_path / "train.xyz", tmp_path / "test.xyz", 2)
    t = MaceTrainer({}, directory=tmp_path)
    with pytest.raises(ValueError, match="at least one training structure"):
        t._prepare_dataset(d)
