(global-optimisation-population)=

# population

All global optimisation methods share a population definition. `search_space`
defines the structures and proposal rules; `search_size` controls candidate
counts. Named builders are reusable recipes: initialization and GA completion
can request candidates from the same builder.

```yaml
population:
  search_space:
    periodic: true
    composition: {Cu: 7, Ni: 6}
    cell: [20.0, 20.0, 20.0]
    groups:
      active: "not tag 0"
      buffer: "tag 0"
    particles:
      kind: molecule
      connectivity:
        rebuild: false
        bond_scale: 1.2
        bond_overrides: {}

  search_size:
    initial:
      total_size: 4
      builder_allocations:
        - builder: random
          size: 4
    generation:
      total_size: 2
    retained: 4

  builders:
    random:
      method: random_structure_improved
      region:
        method: sphere
        origin: [10.0, 10.0, 10.0]
        radius: 3.0

  comparator:
    method: interatomic_distance
```

The complete runnable input is
`examples/global_optimisation/genetic_algorithm/population.yaml`; pair it with
`examples/global_optimisation/runtimes/emt.yaml`.

## construction settings

Builders inherit applicable settings from `search_space`:

- `periodic` defaults to `true` and controls population periodicity.
- `composition` describes the generated particles. With `substrate`, it describes
  particles added to the support. It does not prevent subsequent exchange moves.
- `substrate` is an optional file containing one support structure.
- `cell` accepts three lengths, a 3×3 matrix, or `vectors` containing a fixed
  matrix. Without an explicit cell, a substrate supplies its own cell.

If both substrate and cell are provided, an all-zero substrate cell is filled
without scaling Cartesian positions. An existing cell must match within numerical
tolerance. Periodic structures require a full-rank cell. Direct builders load
complete candidates; the support is never appended again. Their cells receive
the same fallback and consistency checks.

`random_bulk` also accepts variable-cell generation settings:

```yaml
population:
  search_space:
    periodic: true
    composition: {Cu: 4}
    cell:
      volume: 48.0
      bounds:
        a: [3.0, 6.0]
        b: [3.0, 6.0]
        c: [3.0, 6.0]
        phi: [60.0, 120.0]
        chi: [60.0, 120.0]
        psi: [60.0, 120.0]
```

Variable-cell candidates are checked against the bounds, not one exact matrix.
Bulk generation cannot use a substrate. Runtime settings control cell relaxation.

`random_structure_improved`, `random_bulk`, and `adsorbate_insertion` inherit
composition where applicable. Other builders keep their own construction
interfaces; all population builders receive output cell and restraint checks.
Explicit builder construction settings override inherited defaults. Shared cell
consistency requirements still apply. A modern population supplies GA geometry
from the search definition instead of requiring a named reference builder.

## groups and particles

`search_space.groups` contains `active` and `buffer` group expressions. Active
defaults to nonzero-tag atoms (all atoms for untagged input); buffer defaults to
empty. `environ` is their derived complement.

:::{note}
Active and buffer must not overlap. Operators default to active; explicit scopes
can include buffer. Runtime constraints control freezing independently.
:::

Membership persists through search and restart. New inserted atoms join active.
Structural comparators also default to active; their `group_expression` can
include buffer or environ. Energy comparisons use the complete candidate energy.

`search_space.particles.kind` defaults to `molecule`: tagged fragments act as
particles. Use `atom` for individual atoms, or `particle_kind` on an operator.
Connectivity defines bonds independently of restraints. `rebuild: false` retains
existing tags; rebuilding currently supports BH only. See the
{doc}`BH operator guide <bh/operators/index>` for details.

## shared restraints and extinction

Builders and operators inherit these defaults:

```yaml
restraints:
  - name: geometric
    covalent_ratio: [0.8, 2.0]
    allow_isolated: false
```

Place a list under `population.search_space.restraints` to change it globally.
A local builder/operator list replaces the inherited list; `[]` disables it.
Geometric checks examine selected particles against their surroundings. Named
`contact_count` and `coordination` entries use the fields described in the
{doc}`builder restraint guide <../builders/random>` and their declared scope.
Legacy `type` entries remain accepted for those two checks.

Builders may avoid collisions while placing particles, then check the complete
candidate. Operators check the completed proposal without retrying until it
passes. Standard MC remains unrestrained; this inheritance applies to population
searches.

`search_space.thanos` excludes evaluated candidates from the retained population.
It does not constrain relaxation:

```yaml
thanos:
  - name: restraints
    restraints:
      - type: contact_count
        pair: [Cu, Cu]
        max: 0
        distance: {min: 0.0, max: 1.5}
        scope: all_atoms
```

See {doc}`population/thanos` for extinction rules.

## sizes and reusable builders

`search_size.initial.total_size` is filled by explicit `builder_allocations`;
their `size` values must sum to the total. `generation.total_size` controls new
work per generation. `retained` is the maximum number of distinct eligible
candidates kept for selection and defaults to the generation size.

All three sizes must be positive. Retention can contain fewer candidates when
there are insufficient distinct eligible results. Evaluated structures remain
in the database even when excluded from retention.

GA completion references the same named recipes:

```yaml
strategy:
  completion:
    builders:
      - name: random
        proportion: 1.0
```

Every entry is a dictionary. `proportion` defaults to `1.0`; positive finite
values are normalized. Allocation uses largest remainders with declaration-order
ties. This list cannot be combined with mutation completion.

## comparator

`comparator` determines similarity within each composition. Candidates are ranked
by the strategy objective, then distinct eligible candidates fill the retained
population. See {doc}`operators/comparators/index` for available methods.

## compatibility

Existing `system` inputs retain their previous behavior. The new hierarchy uses
`population.search_space` and `population.search_size`; do not mix the nested
layout with legacy top-level physical settings. `particle_kind` replaces the
operator spelling `search_unit_kind`, which remains accepted. Legacy
`completion.builder_proportions` remains supported but cannot be mixed with
`completion.builders`. Start a new search directory when changing a running
search's definition.

```{toctree}
:maxdepth: 1
:hidden:

population/thanos
```
