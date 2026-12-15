(potential-mace)=

# mace

The `mace` provider loads local MACE checkpoints.

## requirements

From the repository root:

```shell
python -m pip install -e '.[mace]'
```

For Linux with CUDA 12.8, use this command instead, in a separate environment
from providers with conflicting dependencies:

```shell
python -m pip install -e '.[mace]' 'torch==2.11.0+cu128' --extra-index-url https://download.pytorch.org/whl/cu128
```

The explicit PyTorch version selects the CUDA 12.8 build. On macOS, use the
standard installation command above.

The extra installs `mace-torch` and PyTorch for inference and training,
including `mace_run_train`. See {doc}`../installation` for CPU/GPU setup,
verification, and dependency conflicts with other providers.

LAMMPS requires a separate binary with the MACE pair style and a compatible
exported model.

## backends

| Potential backend | Executor | Default | Description |
| --- | --- | --- | --- |
| `ase` | `ase` | Yes | MACE Python calculator. |
| `lammps` | `lammps` | Yes | LAMMPS with an exported MACE model. |

Backend defaults depend on the executor. The comments in each configuration
show whether `potential.backend` can be omitted.

## configurations

### ase + ase

```yaml
potential:
  provider: mace
  backend: ase  # Optional; default for the ase executor.
  parameters:
    model: ./mace.model
    type_list: [H, O]
    precision: float32
    estimate_uncertainty: false
executor:
  provider: ase
  method: spc
```

### lammps + lammps

```yaml
potential:
  provider: mace
  backend: lammps  # Optional; default for the lammps executor.
  parameters:
    model: ./mace-lammps.pt
    type_list: [H, O]
    command: lmp
executor:
  provider: lammps
  method: spc
```

### Symmetrix + LAMMPS

Set `interface: symmetrix` to use the Symmetrix pair style.
Export the original MACE checkpoint with the same Symmetrix version used
to build LAMMPS; a TorchScript `_compiled.model` is not a Symmetrix model:

```shell
symmetrix_extract_mace --model mace.model --atomic-numbers 1 8 --output mace.json
```

```yaml
potential:
  provider: mace
  backend: lammps
  parameters:
    interface: symmetrix
    model: ./mace.json
    type_list: [H, O]
    precision: float64
    command: /path/to/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half
executor:
  provider: lammps
  method: spc
```

`float64` selects `symmetrix/mace`; `float32` (the provider default)
selects `symmetrix/mace/float32`. The command above uses a CUDA/Kokkos
build with one visible GPU per process. For CPU execution, omit the
Kokkos flags and use a compatible CPU build. GDP does not add launcher
or GPU flags automatically. The element order in `type_list` determines
LAMMPS atom types and is preserved in `pair_coeff`.

The default `interface: default` retains the original
`mace no_domain_decomposition` TorchScript interface.
See the [Symmetrix LAMMPS instructions](https://github.com/wcwitt/symmetrix/tree/main/pair_symmetrix)
for supported builds and model export.

### parameter notes

`model` accepts an existing path or list of paths. The ASE adapter passes
`precision` (default `float32`) as `default_dtype`, selecting CUDA if available
and CPU otherwise. Multiple models with `estimate_uncertainty: true` enable
a committee; otherwise only the first is used. This adapter expects local
files rather than foundation-model names.

The LAMMPS interface requires exactly one exported model; `command` defaults
to `lmp`.

See {doc}`../trainers/mace` for training.

### mace-omat-0 small runtime

For these global optimisation examples, store model files in `models/` under
the repository root and run from the exploration's method folder. The supplied
runtime paths use `../../../models/` relative to that working directory.

Supply your own checkpoint at `./models/mace-omat-0-small.model`, or update
`potential.parameters.model` in this reusable local-relaxation runtime:

```{literalinclude} ../../../examples/global_optimisation/runtimes/mace_omat_small.yaml
:language: yaml
```

Use it with any exploration whose elements and chemistry are supported by the
model. Add system-specific constraints to your own runtime copy when needed.
This runtime uses GDPy's standard ASE path. The compiled timings below were
measured with the upstream calculator; GDPy's current MACE adapter does not
forward `compile_mode`.

## foundation-model cpu inference

Local checkpoints from the
[official MACE foundation registry](https://github.com/ACEsuit/mace-foundations)
were tested on the {ref}`shared 184-atom CPU fixture <potential-cpu-inference-comparison>`
with float32, one thread, and dispersion and specialized acceleration disabled.
Each timing excludes loading and compilation. All outputs were finite.

| Checkpoint | Standard CPU | `compile_mode="default"` |
| --- | ---: | ---: |
| MP-0a Small | 895.0 ms | — |
| MP-0b Small | 665.0 ms | — |
| MP-0b2 Small | 503.3 ms | **286.2 ms** |
| OMAT-0 Small | 732.9 ms | **373.9 ms** |
| OMAT-0 Medium | 1,570.0 ms | 1,117.4 ms |

Compilation was tested directly with the upstream `MACECalculator`, using
`device="cpu"`, `default_dtype="float32"`, and `compile_mode="default"`.
MP-0a Small and MP-0b Small were tested on their standard paths only.
MP-0b2 Small was the fastest of these tested configurations. Compilation made
OMAT-0 Small about twice as fast as its standard path and three times faster
than compiled OMAT-0 Medium.

## interface selection

Both `backend: ase` and `backend: lammps` accept
`potential.parameters.interface: default | symmetrix` (default: `default`).
The former `lammps_interface` parameter has been removed and raises a migration
error. Replace its value `mace` with `interface: default`, or
`symmetrix` with `interface: symmetrix`.

Export the model with `symmetrix_extract_mace` using the same Symmetrix version
as the runtime. Both Symmetrix backends require an exported `.json` file.

```yaml
potential:
  provider: mace
  backend: ase
  parameters:
    interface: symmetrix
    model: ./mace.json
    type_list: [H, O]
    precision: float32
    use_kokkos: true
executor:
  provider: ase
  method: spc
```

For ASE, this selects `symmetrix.Symmetrix`. `use_kokkos` defaults to
`true` and selects the installed Kokkos implementation; set `false` for
non-Kokkos CPU evaluation. GPU execution requires a CUDA-enabled build.
`precision` defaults to `float32` and also accepts `float64`.
Multiple JSON models support committees via `estimate_uncertainty: true`.

For LAMMPS, set both backend and executor to `lammps`, remove
`use_kokkos`, and supply `command` for a Symmetrix-enabled LAMMPS binary.
Float32 selects `symmetrix/mace/float32`; float64 selects
`symmetrix/mace`. For Kokkos GPU execution, include
`-k on g 1 -sf kk -pk kokkos newton on neigh half` in the command.
