from pathlib import Path
import shlex
import json

import pytest
import yaml

from gdpx.providers.mace.trainer import MaceTrainer
from gdpx.providers.mace.data import MaceDataloader


def test_xyz_serialization_preserves_seed_and_keys(tmp_path):
    from gdpx.data.loaders.dataset import XyzDataloader
    from gdpx.data.loaders.factory import create_dataloader
    d = XyzDataloader(tmp_path, random_seed=1112, prop_keys=[("energy", "free_energy")])
    d.rng.random(5)
    clone = create_dataloader(d.as_dict())
    assert clone.init_random_seed == 1112
    assert clone.prop_keys == d.prop_keys
    assert clone.rng.random() == XyzDataloader(tmp_path, random_seed=1112).rng.random()
