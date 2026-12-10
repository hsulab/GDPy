(ga-multi-move-mutation)=

# multi_move

Translate multiple eligible particles independently in one mutation:

```yaml
operators:
  mutation:
    method: multi_move
```

GA uses the same `particles`, `fraction` (default `0.4`), and `max_disp`
(default `0.8` Å) rules as {ref}`BH multi_move <sampling-operator-multi-move>`.
Each particle is selected independently; its displacement is sampled uniformly
inside a sphere of radius `max_disp`. Selection is retried if none are selected.

The default scope is `active`. Tagged fragments translate rigidly under
`system.search_units.kind: molecule`; `search_unit_kind: atom` selects individual
atoms. An optional `particles` filter selects chemical symbols or molecular
formulas. Runtime-fixed atoms are excluded. Geometry restraints validate the
completed offspring, including contacts with the retained environment.

`probability` controls the mutation's relative selection weight separately from
`fraction`. The former `rattle` name and its `rattle_strength`/`rattle_prop`
arguments are removed; use `multi_move` with `max_disp`/`fraction`.
