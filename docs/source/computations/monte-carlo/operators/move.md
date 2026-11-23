(sampling-operator-move)=

# `move`

Translate one randomly selected particle while preserving composition.

## configuration

Place this fragment under `executor.parameters.setup.operators` for MC/HMC
or `strategy.operators` for basin hopping. Preset MC and hybrid MC set
temperature under `parameters.setup.ensemble`; basin hopping adds it to
the operator:

```yaml
- method: move
  particles: [Cu]
  max_disp: 0.8
```

## settings

| Setting | Meaning | Default |
| --- | --- | --- |
| `particles` | Eligible symbols or molecular formulas | All eligible particles |
| `max_disp` | Translation distance in Å | 2.0 |

See {ref}`sampling-operator-shared-settings` for temperature, relative selection
weights, regions, particle tags, and distance checks.

## proposal and acceptance

The operator selects one eligible tagged particle in the region and draws a
random direction. In the current implementation, its center moves by exactly
`max_disp`; this is not a uniform draw between zero and that distance. Molecular
particles are also randomly rotated. Atoms sharing a tag move as one particle.

A configured geometric restraint checks the constructed proposal against
surrounding particles. Failure restores the edits. With empty restraints,
no distance or isolation filter is applied.

Composition is unchanged. After runtime evaluation, acceptance uses the energy
change and `temperature`. Increase `max_disp` to explore farther from the current
structure; smaller values make more local proposals.

See the {doc}`canonical MC example <../mc/examples/canonical>` for a complete
EMT run. BH can reuse this operator before relaxation.
