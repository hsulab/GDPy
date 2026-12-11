# fixed-cell relaxation

Use `min` to relax atomic positions while holding the simulation cell fixed.

Generate the input files as described in {doc}`index`, then use
`examples/compute/tasks/relaxation.yaml`:

```yaml
potential:
  provider: emt
executor:
  provider: ase
  method: min
  parameters:
    output:
      trajectory:
        period: 1
    stop:
      fmax: 0.05
      steps: 100
```

From the repository root:

```shell
gdp -d min-demo -r examples/compute/tasks/relaxation.yaml compute examples/compute/tasks/dimers.xyz
```

`fmax` is the maximum-force tolerance in eV/Å; `steps` limits the optimizer
iterations. The default ASE optimizer is BFGS. `output.trajectory.period: 1` saves every
step. The three initial Cu–Cu separations should relax toward the same EMT
minimum. Inspect `min-demo/results/end_frames.xyz` and the convergence report;
reaching the step limit alone does not establish convergence.

## optimizer configuration

Select the algorithm under `executor.parameters.setup.optimizer`:

```yaml
executor:
  provider: ase
  method: min
  parameters:
    setup:
      optimizer:
        name: bfgs
        parameters:
          maxstep: 0.2
    stop:
      steps: 1000
      fmax: 0.05
```

For ASE `min`, GDPy currently exposes `bfgs` only; it is also the default when
`optimizer` is omitted. `maxstep` limits optimizer displacements in Å and
defaults to 0.2. Optimizer names and algorithm parameters depend on the executor
provider; the availability of an algorithm in ASE alone does not expose it
through GDPy.

For MC, place `optimizer`, `constraint`, and `stop` directly under
`parameters.setup.evaluation`, without `parameters` or `setup` wrappers, as shown
in {doc}`biased Monte Carlo <../monte-carlo/biased-mc>`. There, the initial
structure and each valid proposal are minimised before acceptance. Both
minimisation limits are required explicitly; a step-limited endpoint is used
even if it has not met the force tolerance.

To freeze atoms, add a `fix_atoms` entry to `executor.parameters.setup.constraints`:

```yaml
constraints:
  - name: fix_atoms
    group: "zbot 4"
```

This fixes the bottom four atoms; `constraint: "zbot 4"` is the equivalent
runtime shorthand. Use `group: "index 0"` for the first atom.
See {doc}`../../groups-and-constraints` for selection syntax and indexing conventions.

To change machine resources, add a scheduler as described in
{doc}`../schedulers`.
