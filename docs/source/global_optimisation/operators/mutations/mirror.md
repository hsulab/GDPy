(ga-mirror-mutation)=

# mirror

The `mirror` mutation selects approximately half of the mobile atoms of each
element on one side of a randomly oriented cutting plane through their mean
position. It mirrors those atoms to replace the other half, preserving the
number of atoms of each element. The fixed substrate is retained. Trials that
violate minimum distances within the mobile structure or to the substrate are
rejected.

For an atomic cluster search, configure:

```yaml
system:
  periodic: false
  search_units:
    kind: atom
strategy:
  operators:
    mutation:
      - method: mirror
        probability: 1.0
        reflect: false
```

This is a configuration excerpt; the remaining system and strategy settings
must still be supplied. `probability` is the relative selection weight when
several mutations are configured, and defaults to `1.0`. It does not guarantee
that a valid mirrored offspring will be produced.

## parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `reflect` | `false` | Also reverse the mirrored half's coordinates parallel to the cutting plane, relative to the mobile structure's mean position. |

The mutation makes up to 1000 attempts to find an offspring satisfying the
minimum-distance checks. After more than half the attempts, a trial that passes
the internal mobile-atom distance check triggers a switch of `reflect` for
subsequent attempts. If the attempt limit is exhausted, no offspring is returned.

The population and reference builder supply the minimum bond distances,
number of mobile atoms, and random-number stream automatically.

## fragment preservation

Mirror offspring retain the parent's tags at the same atom indices, including
on mobile atoms. Retaining these labels does not preserve the geometry of atoms
sharing a tag: the mutation still moves and replaces atoms individually.

`mirror` currently operates on individual atoms and cannot preserve molecular
fragments. With `system.search_units.kind: molecule` (the default), the GA rejects
this mutation during operator setup with an error stating that `MirrorMutation`
cannot guarantee fragment preservation. This also applies when every tagged
fragment contains only one atom: the check is based on the operator's declared
capability, rather than the input's fragment sizes.

To use `mirror` with a molecule-wise system default, set
`search_unit_kind: atom` on that mutation. The old `use_tags` operator setting
is still rejected. Alternatively, set `system.search_units.kind: atom` to
change the default for the whole search; individual operators can override it.

For a molecular search that must retain fragment geometry, use a compatible
mutation such as {ref}`multi_move <ga-multi-move-mutation>` or
{ref}`multi_swap <ga-multi-swap-mutation>`. Supporting mirror mutation with molecule-wise
operations requires a fragment-aware implementation; changing its kind to
`molecule` cannot provide that behavior.
