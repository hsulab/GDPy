(potential-plumed)=

# plumed

The `plumed` provider exposes gdpx’s PLUMED bias calculator through the ASE materializer.

## requirements

Install the PLUMED Python bindings and a compatible PLUMED kernel library.

## backends

| Potential backend | Executor | Default | Description |
| --- | --- | --- | --- |
| `ase` | `ase` | Yes | ASE-compatible calculator. |

Backend defaults depend on the executor. The comments in each configuration
show whether `potential.backend` can be omitted.

## configurations

### ase + ase

```yaml
potential:
  provider: plumed
  backend: ase  # Optional; default for the ase executor.
  parameters:
    inp: ./plumed.inp
    kT: 0.02585
    use_charge: false
    update_charge: false
executor:
  provider: ase
  method: spc
```

`inp` accepts an existing file (default `./plumed.inp`) or a list of PLUMED
input lines. File input has comments and blank lines removed. `kT` supplies
thermal energy in ASE energy units; the adapter default is `1.0`, so set it
explicitly for the intended temperature. Charge options default to `false`.

This calculator supplies only the bias contribution. Combining it with a
physical host potential requires an explicit integration; see
{doc}`../computations/index`.

## native LAMMPS input templates

For a LAMMPS MD executor with a PLUMED-enabled executable, use
`executor.parameters.setup.plumed`. This runs PLUMED inside LAMMPS; Python
PLUMED bindings are not required. A list of input lines or multiline input text
is accepted, as is an explicit template file:

```yaml
executor:
  provider: lammps
  method: md
  parameters:
    setup:
      ensemble: {method: nvt, temperature: 298.15}
      plumed:
        template: ./plumed.dat
        parameters: {}
  broadcast:
    setup.plumed.parameters:
      - {distance: 2.05, angle: 2.71}
      - {distance: 2.14, angle: 2.72}
dispatch:
  worker: batch
  pairing: zip
  batch_size: 4
```

In `plumed.dat`, use placeholders such as `{{distance}}` and `{{angle}}`.
Substitution is literal, not an expression language. Values must be finite
numbers or single-line strings. Missing or unused parameters and malformed
placeholders raise errors. Native PLUMED `${...}` syntax is preserved.
Template paths in loaded YAML files are relative to that YAML file; in-memory
mappings resolve paths relative to the current working directory.

Each parameter mapping above produces one complete runtime, paired with the
corresponding input structure. Rendered PLUMED lines are frozen in the compute
plan before submission, so execution and restart do not reread the template.
The output stride follows `output.trajectory.period`. The generated LAMMPS
input activates `fix plumed` and includes its bias in potential energy.
This interface supports MD only and does not register a general PLUMED modifier.
