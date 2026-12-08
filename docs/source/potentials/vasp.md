(potential-vasp)=

# vasp

The `vasp` provider configures VASP electronic settings and pseudopotentials.

## requirements

Provide a VASP executable, pseudopotential directory, and INCAR. The ASE interface additionally requires `vasp_interactive`.

## backends

| Potential backend | Executor | Ionic motion |
| --- | --- | --- |
| `vasp` | `vasp` | VASP performs minimization or MD. |
| `interactive` | `ase` | ASE controls minimization or MD through an interactive VASP calculator. |

Each executor defaults to the backend shown above. The examples specify
`potential.backend` explicitly; it may be omitted. Backend names are scoped
to the potential provider. The Python package remains `vasp_interactive`.

Additional potential parameters are passed to the corresponding calculator;
`vdw_path` sets the van der Waals kernel directory when needed.

## configurations

### vasp + vasp

```yaml
potential:
  provider: vasp
  backend: vasp  # Optional; default for the vasp executor.
  parameters:
    command: mpirun -n 32 vasp_std
    pp_path: /path/to/potentials
    incar: ./INCAR
    kpts: [1, 1, 1]
executor:
  provider: vasp
  method: min
  parameters:
    stop:
      fmax: 0.05
      steps: 100
```

### Initial magnetic moments

For the native `vasp` executor, `potential.parameters.magmom_init` accepts a
mapping, a per-atom numeric list, or a string of ordered atom-group assignments.
The recommended mapping form uses standard `group_expression` selectors as keys:

```yaml
potential:
  provider: vasp
  backend: vasp
  parameters:
    ispin: 2
    nupdown: 4
    magmom_init:
      "symbol Co": 2
      "symbol Ti and id 132 163 183 191": -1
```

This initializes Co at +2 mu_B, the four selected atoms at -1 mu_B, and all
other atoms at zero. Entries apply in YAML order; the last matching entry wins.
Unmatched groups leave current values unchanged. Group-expression mappings
default to zero and need no separate assignment syntax.

Selectors use the existing group syntax, including `symbol Co`, `id 1:4`,
`index 0 3`, `tag 1`, `ztop 16`, and combinations such as
`symbol Ti and id 132 163 183 191`. **`id` is one-based; `index` is zero-based.**
Indices refer to the supplied structure before ASE's species sorting. Values
must be finite scalar numbers in mu_B; arbitrary Python expressions and
noncollinear vectors are not supported. A species shorthand such as `Co: 2`
can also be mixed with expression keys and is interpreted as `"symbol Co": 2`.

For a four-atom input ordered Ti, Co, O, Ti, the numeric-list form is:

```yaml
magmom_init: [0, 2, 0, -1]
```

The list must contain exactly one finite scalar number per input atom, before
ASE's species sorting. Numeric strings, booleans, and nested vectors are rejected.
The existing ASE option `magmom: [...]` also remains supported; when both are
specified, `magmom_init` takes precedence on a fresh native VASP run.

For backward compatibility, a mapping containing **only bare chemical symbols**,
such as `magmom_init: {Co: 2.0, Ti: 0.0, O: 0.0}`, retains its historical default
of +1 mu_B for unspecified species. Use `"symbol Co": 2` rather than `Co: 2`
when you want unspecified atoms to default to zero.

The earlier string format remains supported:

```yaml
magmom_init: "default = 0; symbol Co = 2; id 132 163 183 191 = -1"
```

Each string rule is `selector = moment`, separated by semicolons, and later
rules override earlier ones. `default` selects every atom; without that rule,
string expressions start from zero.

`magmom_init` overrides a scalar `magmom`/INCAR MAGMOM on a fresh native VASP run.
It initializes moments, rather than constraining their converged values, and
does not reset moments when continuing an electronic checkpoint. `NUPDOWN`,
when specified separately, fixes the total spin imbalance only.

### Electronic restart output

Use the backend-neutral output option to save wavefunctions for continuation:

```yaml
executor:
  provider: vasp
  method: min
  parameters:
    output:
      electronic_checkpoint:
        enabled: true
        keep: 2
```

For VASP, an explicit block sets `LWAVE` to `enabled` and sets `LCHARG=false`.
Only WAVECAR is written as electronic restart output, avoiding the additional
CHGCAR storage cost. A WAVECAR-only restart uses `ISTART=1, ICHARG=0`; the
charge density is constructed from the restored wavefunctions. Existing
CHGCAR checkpoints remain supported as restart inputs.

The explicit output policy overrides native INCAR write flags on fresh runs
and restarts. Setting `enabled: false` disables both write flags. Omitting the
block preserves existing native settings; an empty block defaults to disabled.
The option controls writing, not whether existing checkpoints are read.
Native LH5 output is currently rejected when this option is enabled because
GDP's VASP restart reader uses WAVECAR, not vaspwave.h5.

The public option describes electronic wavefunction checkpoints rather than
backend filenames. VASP implements the translation here; other DFT providers
must implement their own translation before accepting this option. Enable
graceful stopping separately for time-limited jobs: merely requesting output
does not protect a write interrupted by a hard Slurm timeout.

### Electronic checkpoint retention

`output.electronic_checkpoint.keep` defaults to 2. A positive integer retains
that many certified **archived** WAVECAR checkpoints, in addition to the active
run's files. Set `keep: null` to retain all electronic files. Retention runs
only when electronic checkpoint output is explicitly enabled.

After VASP exits successfully, GDP certifies the new checkpoint only if:

- WAVECAR, OUTCAR, and OSZICAR were refreshed during this invocation.
- OUTCAR contains completed timing/accounting output.
- The final OSZICAR ionic summary is present and both electronic energy changes
  satisfy EDIFF.
- CONTCAR can be read as a nonempty cell.
- WAVECAR's header and spin/k-point/band record layout are consistent with its
  file size (formats 45200/45210 and 53300/53310).

These checks detect stale, missing, truncated, and unconverged output without
reading all wavefunction coefficients. They do not prove freedom from arbitrary
binary corruption or guarantee that VASP will accept every checkpoint.

A small `.electronic-checkpoint.json` records the successful validation and the
sizes/timestamps of its supporting files. It moves with the numbered checkpoint;
changes to the evidence invalidate certification. Existing unmarked checkpoints
do not count as certified backups.

GDP prunes WAVECAR and CHGCAR only from directories **older than the oldest of
the retained certified backups**, and only after the new active output has been
certified and enough certified archives exist. A timeout, failed command, invalid
output, or insufficient backups causes no pruning. Uncertified newer archives
may therefore temporarily exceed the configured count. Electronic symlinks are
left alone.

Retention never deletes checkpoint directories, geometry, logs, INCAR, or the
shared POTCAR/KPOINTS/sorting files. In particular, `0000.run` remains available
even when its old WAVECAR and CHGCAR are pruned.

### Shared inputs on restart

The first run writes ordinary VASP inputs. When GDP creates the first checkpoint,
`0000.run` retains the real `POTCAR`, `KPOINTS`, and `ase-sort.dat`. Subsequent
restarts generate a regular `INCAR`, copy the preceding `CONTCAR` to a regular
`POSCAR`, and use relative links for the unchanged inputs:

```text
POTCAR                -> 0000.run/POTCAR
KPOINTS               -> 0000.run/KPOINTS
ase-sort.dat          -> 0000.run/ase-sort.dat
0001.run/POTCAR       -> ../0000.run/POTCAR
0001.run/KPOINTS      -> ../0000.run/KPOINTS
0001.run/ase-sort.dat -> ../0000.run/ase-sort.dat
```

All four usual VASP input names remain in the working directory, so a manual
VASP invocation uses the same inputs as GDP. Restarts initialize ASE and call
its INCAR writer directly; they do not call its full input writer or regenerate
POTCAR, KPOINTS, or the sorting file. Calculations using KSPACING retain their
existing convention of having no KPOINTS file.

Before reusing files, GDP checks pseudopotential contents, k-point input,
species ordering, and ASE's sort/resort mapping against the first run.
Incompatible settings require a new calculation directory. When creating a
checkpoint, GDP adjusts the links for the new directory depth and converts
identical regular copies in older checkpoints into links; differing historical
inputs are retained.

Keep `0000.run` with the calculation: it owns the shared inputs and must not be
deleted while other runs reference it. Move or archive the whole calculation
directory to preserve the relative links. GDP does not prune numbered VASP
checkpoints. WAVECAR and CHGCAR remain separate writable restart files.

### Optional graceful stopping under Slurm

For the native VASP `min` executor, configure the OUTCAR watcher explicitly:

```yaml
executor:
  provider: vasp
  method: min
  parameters:
    setup:
      graceful_stop:
        enabled: false
        margin_seconds: 7200
        poll_interval_seconds: 30
        checkpoint_margin_seconds: 300
        safety_factor: 1.5
        window: 5
        min_samples: 2
    stop:
      fmax: 0.05
      steps: 100
```

The block is optional and `enabled` defaults to `false`. When enabled, GDP's
background thread reads only newly appended OUTCAR data, logging each completed
geometry's full SCF-cycle wall time from `LOOP+`. It ignores the first cycle
of each VASP invocation and keeps the latest `window` subsequent timings.

Until `min_samples` timings are available, `margin_seconds` is the fallback
reserve before the Slurm deadline. After that, the reserve is:

```text
max(safety_factor * recent_mean,
    recent_maximum,
    safety_factor * elapsed_since_last_cycle_observed)
+ checkpoint_margin_seconds + poll_interval_seconds
```

When remaining time is at or below this reserve, GDP writes `LSTOP = .TRUE.`
to STOPCAR. This lets VASP finish an ionic step and write its checkpoint.
The elapsed-time term increases the reserve when the current cycle runs longer
than the recent history. The first cycle is excluded because cold-start SCF
costs can be much larger than later cycles. `LOOP:` electronic-iteration timings
are not used as full-cycle samples.

All defaults are shown above. Durations must be finite and positive,
`safety_factor` must be at least 1, and the positive integer `min_samples`
must not exceed `window`. Set `output.electronic_checkpoint.enabled: true`
to save wavefunctions for restart. Choose a fallback and write allowance appropriate
for the system; runtime estimates cannot guarantee completion of an unexpectedly
slow SCF or checkpoint write.

Slurm job metadata supplies the allocation deadline. An enabled run fails
before launching VASP if the deadline is unavailable or less than the fallback
margin remains. Missing or unreadable OUTCAR data uses the fallback reserve;
file replacement or truncation resets the timing history. The watcher stops
when the VASP subprocess exits and removes only its own unchanged STOPCAR.
There are no environment-variable tuning switches.

### interactive + ase

This backend additionally requires the `vasp_interactive` Python package.

```yaml
potential:
  provider: vasp
  backend: interactive  # Optional; default for the ase executor.
  parameters:
    command: mpirun -n 32 vasp_std
    pp_path: /path/to/potentials
    incar: ./INCAR
    kpts: [1, 1, 1]
executor:
  provider: ase
  method: min
  parameters:
    stop:
      fmax: 0.05
      steps: 100
```

### interactive + ase with dft-d3

Add external DFT-D3 through a runtime modifier:

```yaml
potential:
  provider: vasp
  backend: interactive  # Optional; default for the ase executor.
  parameters:
    command: mpirun -n 32 vasp_std
    pp_path: /path/to/potentials
    incar: ./INCAR
modifiers:
  - provider: dftd3
    backend: ase  # Optional; default for the dftd3 modifier.
    parameters:
      method: PBE
      damping: d3bj
executor:
  provider: ase
  method: min
  parameters:
    stop:
      fmax: 0.05
      steps: 100
```

This requires `dftd3.ase`. The modifier adds its energy and forces to the VASP
results; VASP is paused while modifiers run. Do not also enable the same
dispersion correction inside VASP.

Migration: replace `parameters.interface: vasp_interactive` with
`potential.backend: interactive`. The `vasp_interactive_disp` backend and
`parameters.dispersion` section are removed; move dispersion parameters into
the `dftd3` modifier above, omitting the old `type: dftd3` field.
