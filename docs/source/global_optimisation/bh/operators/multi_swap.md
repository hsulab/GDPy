(sampling-operator-multi-swap)=

# `multi_swap`

Exchange several disjoint pairs of differently typed particles in one proposal:

```yaml
- method: multi_swap
  particles: [Cu, Ni]
  fraction: 0.5
```

| Setting | Meaning | Default |
| --- | --- | --- |
| `particles` | Eligible species, or explicit pairs such as `[[Cu, Ni], [Cu, O]]` | All different-species pairs |
| `fraction` | Requested fraction of eligible particles participating, in `(0, 1]` | 0.33 |
| `scope` | Search-space selection | `active` |

For `N` particles with a compatible partner, request
`max(1, floor(fraction * N / 2))` pairs, capped by the number of disjoint compatible
pairs available. Random weights select among maximum-cardinality matchings;
a random subset supplies the requested count. Each particle participates at most
once, so the proposal cannot undo an earlier exchange of the same pair.

The two centers of positions exchange by rigid translation. Internal geometry,
orientation, atom order, tags, and composition are preserved, including for
molecules with different sizes. Fixed particles are excluded. Use
`search_unit_kind: atom` for individual atoms.

A proposal without compatible pairs is invalid. Geometric restraints check the
completed proposal once; rejection restores every exchange. GA uses the same
rules. The single-pair `swap` operator remains available for MC and BH.
