(sampling-operator-swap)=

# `swap`

Rearrange two particle types while preserving their total counts.

## configuration

Place this fragment under `executor.parameters.setup.operators` for MC/HMC
or `strategy.operators` for basin hopping. Preset MC and hybrid MC set
temperature under `parameters.setup.ensemble`; basin hopping adds it to
the operator:

```yaml
- method: swap
  particles: [Cu, Ni]
  swap_mode: atomic
  check_used_pairs: false
  max_random_attempts: 1
```

## settings

| Setting | Meaning | Default |
| --- | --- | --- |
| `particles` | Exactly two distinct particle types | Required |
| `swap_mode` | `atomic` or `cop_z` | `atomic` |
| `check_used_pairs` | Avoid retrying the same pair within a proposal | `false` |

See {ref}`sampling-operator-shared-settings` for temperature, relative selection
weights, regions, particle tags, and distance checks.

## proposal and acceptance

The operator chooses one tagged particle of each type. Both types must be
present in the selection region. In `atomic` mode it exchanges their position
arrays, including rotation of molecular groups. Use this mode for atomic swaps
or groups with compatible atom counts; it is not a general swap of unequal-size
molecules.

In `cop_z` mode, each group is translated so that its lowest-z atom lies at the
other group's original center of positions. This gives a z-oriented placement
rule for molecular particles rather than a direct exchange of atom coordinates.

The operator constructs a particle exchange, then applies any configured
restraints. `allow_isolated` belongs to the geometric restraint and is honored
consistently. Missing species makes the proposal invalid.

Acceptance uses energy and temperature; no chemical potentials are needed
because the composition is unchanged. To change elemental counts, use
{doc}`swap_type`.

For equilibrium MC, use atomic particles with `swap_mode: atomic` and disabled
distance checks. The `cop_z` placement rule and molecular reorientation need
separate reverse-proposal analysis; energy-only acceptance does not establish
detailed balance for those settings.
