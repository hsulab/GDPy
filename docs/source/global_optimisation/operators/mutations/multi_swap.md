(ga-multi-swap-mutation)=

# multi_swap

Exchange multiple disjoint pairs of differently typed particles:

```yaml
operators:
  mutation:
    method: multi_swap
    particles: [Cu, Ni]
```

GA uses the same `particles`, `fraction` (default `0.33`), scope, and rigid
translation rules as {ref}`BH multi_swap <sampling-operator-multi-swap>`.
Omitting `particles` permits every different-species pair. A flat list allows
all combinations; a list of pairs restricts which species may exchange.

`fraction` counts participating particles, with two per pair. For example,
`fraction: 0.2` requests one pair in the Cu₇Ni₆ example. Each particle participates
at most once. Particles retain their geometry and orientation, even when the
paired molecules have different sizes.

The default scope is `active`. Runtime-fixed atoms are excluded, and the
completed offspring is checked by the configured restraints. Set
`search_unit_kind: atom` for atom-wise exchanges.

The former GA `swap` name and `swap_ratio` argument are replaced by `multi_swap`
and `fraction`. The old counting rule used the average population per species;
the new rule uses the total eligible population. Start a fresh search after
migrating. MC/BH `swap` still means one pair.

See the {ref}`Cu₇Ni₆ example <ga-alloy-cluster-example>` for a complete GA input.
