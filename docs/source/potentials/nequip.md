(potential-nequip)=

# nequip

The `nequip` provider evaluates NequIP models through ASE or LAMMPS.
For Allegro models, use the separate {doc}`allegro` provider.

## requirements

Install modern NequIP dependencies in a separate Python environment from MACE:

```bash
python -m pip install '.[nequip]' 'torch==2.11.0+cu128' \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

Run this from the GDPx repository root; add `-e` for an editable GDPx install.
The extra installs NequIP >=0.19 for workflows such as Symmetrix model export.
Symmetrix must be installed separately to provide `symmetrix_extract_nequip`.
Keep MACE and NequIP environments separate because their e3nn requirements differ.

The native ASE interface uses
`nequip.integrations.ase.NequIPCalculator.from_compiled_model`.
Compile models for ASE first (use `--target ase` with AOTInductor).
The trainer still uses the legacy `nequip-deploy` workflow and has not been migrated.

## backends

| Potential backend | Executor | Default | Description |
| --- | --- | --- | --- |
| `ase` | `ase` | Yes | NequIP compiled-model Python calculator. |
| `lammps` | `lammps` | Yes | LAMMPS with the NequIP pair style. |
| `lammps` | `ase` | No | LAMMPS evaluates energies and forces; ASE drives the calculation. |

Backend defaults depend on the executor. The comments in each configuration
show whether `potential.backend` can be omitted.

## configurations

### ase + ase

```yaml
potential:
  provider: nequip
  backend: ase  # Optional; default for the ase executor.
  parameters:
    model: ./model.nequip.pt2
    type_list: [H, O]
    estimate_uncertainty: false
executor:
  provider: ase
  method: spc
```

### lammps + lammps

```yaml
potential:
  provider: nequip
  backend: lammps  # Optional; default for the lammps executor.
  parameters:
    model: ./deployed_lammps_model.pth
    type_list: [H, O]
    command: lmp
executor:
  provider: lammps
  method: spc
```

### lammps + ase

```yaml
potential:
  provider: nequip
  backend: lammps  # Required; overrides the default backend for the ase executor.
  parameters:
    model: ./deployed_lammps_model.pth
    type_list: [H, O]
    command: lmp
executor:
  provider: ase
  method: spc
```

### parameter notes

`type_list` maps chemical symbols to the same model type names. The native ASE
interface defaults to `device: cpu`; set it to match the compiled artifact.
`estimate_uncertainty` enables committees. Override species mapping with
`chemical_species_to_atom_type_map` when model type names differ.

For the LAMMPS backend, `command` supplies the executable (default `lmp`).
The default interface uses the first model and requests `newton off`.
Symmetrix requires exactly one JSON model and requests `newton on`.

To migrate `provider: nequip` with `parameters.flavour: allegro`, use
`provider: allegro` and remove `flavour`. Keep `backend: lammps` explicitly when using Allegro with an ASE executor;
Allegro now defaults to direct ASE inference for that executor. Remove a redundant
`flavour: nequip` from NequIP configurations as well.

## interface selection

Both `backend: ase` and `backend: lammps` accept
`potential.parameters.interface: default | symmetrix` (default: `default`).
The former `lammps_interface` parameter has been removed and raises a migration
error. Replace its value `mace` with `interface: default`, or
`symmetrix` with `interface: symmetrix`.

Export the model with `symmetrix_extract_nequip` using the same Symmetrix version
as the runtime. Both Symmetrix backends require an exported `.json` file.

```yaml
potential:
  provider: nequip
  backend: ase
  parameters:
    interface: symmetrix
    model: ./nequip.json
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
Float32 selects `symmetrix/nequip/float32`; float64 selects
`symmetrix/nequip`. For Kokkos GPU execution, include
`-k on g 1 -sf kk -pk kokkos newton on neigh half` in the command.
