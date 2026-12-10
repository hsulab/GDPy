#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import copy
import itertools
import json
import pathlib
import re
import shlex

from typing import Optional


from ase.io import read, write

from gdpx.data.loaders.mace import MaceDataloader

from ..training import BasePotentialTrainer


class MaceTrainer(BasePotentialTrainer):

    name = "mace"
    requires_dataloader = True
    command = "mace_run_train"
    freeze_command = ""

    _train_fname = "_train.xyz"
    _test_fname = "_test.xyz"
    _valid_fname = "_valid.xyz"

    #: Flag indicates that the training is finished properly.
    CONVERGENCE_FLAG: str = "Done"

    def __init__(
        self,
        config: dict,
        type_list: Optional[list[str]] = None,
        train_epochs: int = 200,
        print_epochs: int = 5,
        directory=".",
        command="mace_run_train",
        freeze_command="",
        random_seed: int = None,
        *args,
        **kwargs,
    ) -> None:
        """"""
        super().__init__(
            config=config,
            type_list=type_list,
            train_epochs=train_epochs,
            print_epochs=print_epochs,
            directory=directory,
            command=command,
            freeze_command=freeze_command,
            random_seed=random_seed,
            *args,
            **kwargs,
        )

        self._type_list = type_list

        return

    def _resolve_train_command(self, init_model=None, *args, **kwargs) -> str:
        """"""

        return self.command

    def freeze(self):
        """"""
        name = self.config.get("name", "mace")
        if self.config.get("swa", False) or self.config.get("stage_two", False):
            candidates = [f"{name}_stagetwo.model", f"{name}_swa.model"]
        else:
            candidates = [f"{name}.model"]
        for filename in candidates:
            path = self.directory / filename
            if path.is_file():
                return path
        raise FileNotFoundError(f"No exported MACE model in {self.directory}: {candidates}")

    def _resolve_freeze_command(self, *args, **kwargs) -> str:
        """"""

        return self.freeze_command

    @property
    def frozen_name(self):
        """"""

        return f"{self.name}.model"

    def _update_config(self, dataset, *args, **kwargs) -> dict:
        """"""
        # - update config
        train_config = copy.deepcopy(self.config)
        train_config["name"] = train_config.get("name", "mace")
        for prop in ("energy", "forces", "stress"):
            train_config.setdefault(f"{prop}_key", f"REF_{prop}")
        train_config["seed"] = self.random_seed
        train_config["train_file"] = str(dataset.train_file)
        train_config["valid_file"] = str(dataset.valid_file)
        train_config["valid_fraction"] = 0.0
        test_file = train_config.get("test_file")
        if test_file is not None:
            train_config["test_file"] = str(pathlib.Path(test_file).resolve())
        elif dataset.valid_file == dataset.test_file:
            train_config["test_file"] = str(dataset.test_file)
        else:
            # An empty GDP test split uses one training frame for MACE monitoring.
            # Do not present that frame as an independent test set.
            train_config.pop("test_file", None)

        # TODO: plus one to save the final checkpoint?
        train_config["max_num_epochs"] = self.train_epochs
        train_config["eval_interval"] = self.print_epochs
        train_config["batch_size"] = dataset.batchsize

        swa = train_config.get("swa", False)
        if swa:
            start_swa = train_config.get("start_swa", -1)
            if not (0 < start_swa < self.train_epochs):
                raise RuntimeError(f"{start_swa = } must be smaller than {self.train_epochs = }")
        else:
            ...

        # - misc
        import torch

        train_config.setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")

        restart_latest = train_config.get("restart_latest", True)
        train_config["restart_latest"] = restart_latest

        init_latest = train_config.get("init_latest", None)
        if init_latest is not None and init_latest:
            train_config["init_latest"] = init_latest
            del train_config["restart_latest"]

        train_config["save_cpu"] = True

        # - pop unused...
        train_config.pop("log_dir", None)
        train_config.pop("model_dir", None)
        train_config.pop("checkpoints_dir", None)
        train_config.pop("results_dir", None)

        return train_config

    def get_checkpoint(self):
        """"""

        return pathlib.Path(self.directory / "checkpoints").resolve()

    def _train_from_the_restart(self, dataset, init_model) -> str:
        """Train from the restart.

        Args:
            init_model: The path of the checkpoints folder.

        """
        # if init_model is not None:
        #     raise NotImplementedError(
        #         f"{self.name} does not support initialising from a previous model."
        #     )

        def _get_latest_checkpoint(ckpt_dir, model_name):
            pattern = re.compile(re.escape(model_name) + r"_run-(\d+)_epoch-(\d+)(?:_swa)?\.pt$")
            candidates = []
            for path in ckpt_dir.glob(f"{model_name}_run-*.pt"):
                match = pattern.fullmatch(path.name)
                if match:
                    candidates.append((int(match[2]), path.stat().st_mtime, path))
            return max(candidates, default=(0, 0, None))[2]

        def _check_latest_checkpoint(ckpt_dir, model_name):
            path = _get_latest_checkpoint(ckpt_dir, model_name)
            if path is None:
                return None
            return int(path.name[len(model_name) + len("_run-"):].split("_epoch-")[0])

        # Check dataset type and convert it if necessary
        dataset = self._prepare_dataset(dataset)

        train_config = self._update_config(dataset)

        # make command
        raw_command = self._train_from_the_scratch(dataset, init_model)

        ckpt_dir = self.directory / "checkpoints"
        if not self.directory.exists():
            if init_model is not None:
                model_name = train_config["name"]
                init_model = pathlib.Path(init_model)
                assert init_model.name == "checkpoints"
                self._print(f"init_model: {str(init_model)}")
                ckpt_path = _get_latest_checkpoint(init_model, model_name)
                if ckpt_path is not None:
                    ckpt_dir.mkdir()
                    curr_seed = train_config["seed"]
                    (ckpt_dir / f"{model_name}_run-{curr_seed}_epoch-0.pt").symlink_to(ckpt_path)
                    train_config.pop("restart_latest", None)
                    train_config["init_latest"] = True
                else:
                    self._print(f"FAILED to init from `{str(init_model)}`.")
            else:
                # train from the scratch and no config needs update
                ...
        else:
            if ckpt_dir.exists():
                # continue from the latest checkpoint
                prev_seed = _check_latest_checkpoint(ckpt_dir, train_config["name"])
                self._print(f"{prev_seed =}")
                if prev_seed is not None:
                    train_config["seed"] = prev_seed
                    train_config.pop("init_latest", None)
                    train_config["restart_latest"] = True
            else:
                if init_model is not None:
                    model_name = train_config["name"]
                    init_model = pathlib.Path(init_model)
                    assert init_model.name == "checkpoints"
                    self._print(f"init_model: {str(init_model)}")
                    ckpt_path = _get_latest_checkpoint(init_model, model_name)
                    if ckpt_path is not None:
                        ckpt_dir.mkdir()
                        curr_seed = train_config["seed"]
                        (ckpt_dir / f"{model_name}_run-{curr_seed}_epoch-0.pt").symlink_to(ckpt_path)
                        train_config.pop("restart_latest", None)
                        train_config["init_latest"] = True
                    else:
                        self._print(f"FAILED to init from `{str(init_model)}`.")
                else:
                    # train from the scratch and no config needs update
                    ...

        # MACE's YAML config parser also accepts JSON. Keep the generated input
        # separate from the editable workflow YAML and avoid shell interpolation.
        # E0s is a Python-literal option: preserve integer atomic-number keys.
        if isinstance(train_config.get("E0s"), dict):
            train_config["E0s"] = repr(train_config["E0s"])
        config_path = self.directory / "mace.json"
        config_path.write_text(json.dumps(train_config, indent=2) + "\n")
        command = raw_command + " --config=" + shlex.quote(str(config_path.resolve()))

        return command

    def _export_frames(self, frames):
        """Export raw reference labels without applying ASE constraints."""
        for original in frames:
            atoms = original.copy()
            atoms.calc = copy.deepcopy(original.calc)
            results = {} if original.calc is None else original.calc.results
            for prop in ("energy", "forces", "stress"):
                key = self.config.get(f"{prop}_key", f"REF_{prop}")
                container = atoms.arrays if prop == "forces" else atoms.info
                if prop in results:
                    # Reserved ASE names are written from the calculator itself.
                    if key != prop:
                        container[key] = copy.deepcopy(results[prop])
                elif key not in container:
                    atoms.info[f"config_{prop}_weight"] = 0.0
            # MACE's compatibility reader uses get_forces() for reserved names.
            atoms.set_constraint()
            yield atoms

    def _prepare_dataset(self, dataset, *args, **kwargs):
        """Prepare a MACE dataset for training.

        Currently, it only supports converting xyz dataset.

        """
        self._print(f"{dataset = }")
        # NOTE: make sure the dataset path exists, sometimes it will be access
        #       before training to create a shared dataset
        self.directory.mkdir(parents=True, exist_ok=True)

        if not isinstance(dataset, MaceDataloader):
            set_names, train_frames, test_frames, adjusted_batchsizes = dataset.split_train_and_test()

            # NOTE: merge subsystem training data,
            #       so we need merge all structures into one list
            train_frames = itertools.chain(*train_frames)
            write(self.directory / self._train_fname, self._export_frames(train_frames))

            test_frames = iter(itertools.chain(*test_frames))
            first_test = next(test_frames, None)
            if first_test is None:
                (self.directory / self._test_fname).write_text("")
            else:
                write(
                    self.directory / self._test_fname,
                    self._export_frames(itertools.chain([first_test], test_frames)),
                )

            dataset = MaceDataloader(
                train_file=self.directory / self._train_fname,
                test_file=self.directory / self._test_fname,
                directory=self.directory,
                batchsize=dataset.batchsize,
            )
        else:
            ...

        if (dataset.valid_file == dataset.test_file
                and dataset.test_file.is_file() and dataset.test_file.stat().st_size == 0):
            if not dataset.train_file.is_file() or dataset.train_file.stat().st_size == 0:
                raise ValueError("MACE requires at least one training structure.")
            valid_file = self.directory / self._valid_fname
            write(valid_file, read(dataset.train_file, index=0))
            self._print(
                "MACE: empty test split; copying the first training structure into "
                "validation for monitoring only. It remains in training; no test evaluation."
            )
            dataset = MaceDataloader(
                train_file=dataset.train_file, test_file=dataset.test_file,
                batchsize=dataset.batchsize, directory=dataset.directory,
                valid_file=valid_file,
            )

        return dataset

    def write_input(self, dataset, *args, **kwargs):
        """Convert dataset to the target format and write the configuration file if it has."""
        self._print(f"write {self.name} inputs...")

        # - convert dataset
        dataset = self._prepare_dataset(dataset)

        # - input config
        #   mace uses command line options

        return

    def read_convergence(self):
        """"""
        super().read_convergence()

        converged = False
        logs = list((self.directory / "logs").glob("*.log"))
        if not logs:
            return False
        latest_log = max(logs, key=lambda path: path.stat().st_mtime)
        with open(latest_log, "r") as fopen:
            lines = fopen.readlines()
        if lines and self.CONVERGENCE_FLAG in lines[-1]:
            converged = True

        return converged


if __name__ == "__main__":
    ...
