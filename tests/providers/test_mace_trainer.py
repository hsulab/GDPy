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
