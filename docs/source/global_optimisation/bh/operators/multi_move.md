(sampling-operator-multi-move)=

# `multi_move`

Translate a random subset of eligible particles in one proposal:

```yaml
- method: multi_move
  max_disp: 0.8
  fraction: 0.4
```

| Setting | Meaning | Default |
| --- | --- | --- |
| `particles` | Eligible symbols or molecular formulas | All eligible particles |
| `max_disp` | Maximum displacement length in Å; finite and positive | 0.8 |
| `fraction` | Independent selection probability per eligible particle, in `(0, 1]` | 0.4 |
| `scope` | Search-space selection | `active` |

Each selected particle receives an independent translation sampled uniformly
inside a sphere of radius `max_disp`. Tagged fragments translate rigidly without
rotation. Set `search_unit_kind: atom` for atom-wise displacements.

Selection is retried if no particles were selected, up to `max_random_attempts`.
The geometric restraint checks the completed proposal once; failure rejects
it and restores its edits. `fraction: 1` selects every eligible particle.
`probability` separately controls this operator's selection weight.

GA and BH use the same selection and displacement rules. The former `rattle`
name, `rattle_strength`, and `rattle_prop` arguments are replaced by `multi_move`,
`max_disp`, and `fraction`. Unlike the old component-wise bound, `max_disp`
bounds the full displacement vector. Start a fresh search after migrating.

See {ref}`sampling-operator-shared-settings` for restraints and connectivity.
