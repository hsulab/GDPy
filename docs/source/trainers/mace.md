# mace

## installation

Install the MACE inference and training package from the repository root:

```shell
python -m pip install -e '.[mace]'
```

This installs `mace-torch`, including the `mace_run_train` executable. Set
`trainer.command: mace_run_train` as shown below. See {doc}`../potentials/mace`
for CPU and GPU installation options.

## configuration

**gdp** writes `./_train.xyz` and `./_test.xyz` into the training directory based on
`dataset` and writes a `mace.json` configuration based on `trainer`.

Notice some parameters are override by **gdp** based on the `dataset` and the `trainer`
parameters. The `trainer.config` section is serialized to JSON (`indent=2`) and invoked as
`mace_run_train --config=/absolute/path/mace.json`, which is the training command
supported by MACE.

- seed: Override by `trainer.seed`
- max_num_epochs: Override by `trainer.train_epochs`.
- batch_size: Override by `dataset`.
- train_file: Override as `./_train.xyz`
- valid_file: Override as `./_test.xyz`
- valid_fraction: Always 0.
- device: An explicit setting is preserved; otherwise detected as cpu or cuda. Set
  `device: cuda` when preparing jobs on a CPU login node for GPU execution.
- Boolean values are passed through JSON, supporting both flags and typed booleans.
- Converted XYZ datasets use `REF_energy`, `REF_forces`, and `REF_stress` by
  default. Raw calculator forces are preserved without applying ASE constraints;
  missing labels receive zero property weight. Custom label keys are supported.
- Current `_stagetwo.model` and older `_swa.model` exports are both recognized.
- Restart selects the highest epoch when several checkpoints are retained.

:::{note}
Train set are data used to optimise model parameters. Validation set are data
that helps us monitor the training progress and decide to save the model at which
epoch. Test set are data that neither are trained nor affect our decision on the
model. Some training simplifies these complex concepts and just use one `test` set
for both the validation and the test purposes.
:::

See [MACE] doc for more info about configuration parameters. Example Configuration:

```yaml
dataset:
  name: xyz
  dataset_path: ./dataset
  train_ratio: 0.9
  batchsize: 16
  random_seed: 1112
trainer:
  name: mace
  command: mace_run_train
  config: # This section can be put into a separate file e.g. `./config.yaml`
    name: MACE_model
    valid_fraction: 0.05
    config_type_weights: '{"Default": 1.0}'
    E0s: {1: -12.6261, 8: -428.5812}
    model: MACE
    default_dtype: float32
    hidden_irreps: "128x0e + 128x1o"
    r_max: 4.0
    swa: true
    start_swa: 5
    ema: true
    ema_decay: 0.99
    amsgrad: true
    restart_latest: true
  type_list: ["H", "O"]
  train_epochs: 10
  random_seed: 1112
```

:::{warning}
When `swa` is enabled, set `0 < start_swa < train_epochs`; GDPy validates
this before training.
:::

[mace]: https://github.com/ACEsuit/mace

## All-training datasets

With an empty GDP test split (for example `train_ratio: 1.0`), the MACE adapter
keeps every training frame, writes an empty `_test.xyz`, and copies the first
training frame to `_valid.xyz` for MACE's required monitoring. It does not pass
`test_file` to MACE unless an explicit test file is configured. The one-frame
validation metrics and checkpoint selection are based on a training example;
they do not estimate generalization. Evaluate an independent test set afterward.
The separate validation path survives shared-dataset serialization for committees.

User-authored workflow inputs and configuration files may remain YAML.
The generated `mace.json` in each model directory is a resolved runtime snapshot.
