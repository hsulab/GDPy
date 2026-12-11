(global-optimisation-thanos)=

# thanos

`population.search_space.thanos` excludes evaluated candidates from the retained
population. Extinct candidates remain in `candidates.db` with `extinct=1` but
cannot be selected as parents or chain starts. Any matching rule excludes the
candidate. Omit `thanos` or set it to `null` to disable it.

These rules run after evaluation; they do not constrain relaxation or filter
builder proposals. The snippets below belong under `population.search_space`.

## region

Exclude a candidate when any selected atom lies in the forbidden region:

```yaml
thanos:
  - name: region
    group: "symbol O"
    method: surface
    wrap: [-0.1, 0.9]
    z_range: [0.0, 3.0]
```

`group` selects individual atoms, independently of tags. An empty selection
survives. `method` and the remaining geometry settings define the region.
Here, oxygen atoms at heights from 0 to 3 Å after wrapping cause extinction.
The input coordinates are unchanged.

Other {doc}`region types <../../builders/region>` use their own membership and
boundary conventions. See {doc}`surface <../../builders/regions/surface>` for
wrapping settings.

## geometric rules

Forbid O–O contacts shorter than 1.6 Å:

```yaml
thanos:
  - name: contact_count
    pair: [O, O]
    max: 0
    distance: {min: 0.0, max: 1.6}
    scope: all_atoms
```

`contact_count` limits pair counts; `coordination` limits neighbor counts around
an element. Each entry directly uses the corresponding
{doc}`restraint fields <../../builders/random>`, with `name` identifying the rule.
A failed restraint causes extinction.

Distances are in Å. If omitted, thresholds use covalent-radius sums multiplied
by `covalent_ratio` (default `[0.8, 2.0]`). `scope: all_atoms` ignores tags;
the default `inter_particle` excludes pairs within the same tag.

## particle number

Bound the number of tagged particles with a given formula:

```yaml
thanos:
  - name: particle_number
    number: [CO, 1, 4]
```

This accepts one to four CO particles. Bounds are inclusive; `null` disables
one bound. Counts use tagged particle identities, not bond detection.

Use the same rules when restarting. Legacy `system.thanos`, nested `region`,
and `name: restraints` configurations remain supported.
