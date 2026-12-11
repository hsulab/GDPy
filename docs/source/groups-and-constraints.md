(groups-and-constraints)=

# group and constraints

Groups select atoms within a structure. Components with a `group` parameter,
such as builders, sampling operators, comparators, and restraints, use the same
selection syntax. An executor's `fix_atoms.group` uses that syntax to select atoms
whose positions should remain fixed during a simulation.

## selecting a group

Write selectors directly and quote the complete expression in YAML:

```yaml
group: "symbol Cu O"
```

This selects every Cu and O atom in the input structure. When a component uses
the group evaluator's default `group: null`, all atoms are selected.

| Selector | Example | Selected atoms |
| --- | --- | --- |
| `index` | `` index 0 2 5 `` | Atoms at the listed zero-based ASE indices; list individual indices, without ranges. |
| `id` | `` id 1:4 7 `` | Atoms 1 through 4 and atom 7, using one-based inclusive ranges. |
| `symbol` | `` symbol Cu O `` | Atoms with any of the listed chemical symbols. |
| `tag` | `` tag 1:3 `` | Atoms whose ASE tags are 1, 2, or 3; tag values are not atom indices. |
| `zbot` | `` zbot 4 `` | The bottom four atoms along z. |
| `ztop` | `` ztop 4 `` | The top four atoms along z. |
| `region` | `` region sphere 0 0 0 5 `` | Atoms inside a sphere centered at the origin with radius 5 Å. |

Combine selectors with `and` (intersection), `or` (union), `not` (complement), and parentheses:

```yaml
group: "(symbol Cu or symbol O) and tag 2"
```

The result contains Cu or O atoms that also have tag 2.

Use `not` to select the complement of a group:

```yaml
group: "not tag 0"
# Select nonzero-tag atoms other than oxygen:
# group: "not tag 0 and not symbol O"
```

Operators follow the precedence `not`, then `and`, then `or`; parentheses
are optional around a single selector: `not tag 0` and `not (tag 0)`
are equivalent. Use parentheses to group compound expressions, such as
`not (tag 0 or tag 1)`. Selector arguments end at a boolean operator or
parenthesis. Missing tags follow ASE's zero default, so `not tag 0` selects
no atoms from an untagged structure. Runtime constraints use the same syntax.
Backtick-delimited selectors, literal comparisons such as `tags != 0`, and
arbitrary Python expressions are not supported.

Use `index` or `id` when a component
requires a particular set of atoms, and check that the selection has the atom
count that component expects. For example, a distance restraint requires two
atoms. Group expressions select a set; they do not prescribe its ordering.

Region selectors use a region name followed by its numeric arguments. For
example, `sphere` takes three origin coordinates and a radius. See
{doc}`builders/region` for region geometry and units.

Boolean selectors `is_substrate` and `is_buffer` read per-atom role arrays.
`is_environ` is derived as `is_substrate and not is_buffer`. The names `active`,
`buffer`, and `environ` select the corresponding fixed search groups. Missing
role arrays raise an error. For example, `group: "active or buffer"` selects
both movable search roles; runtime constraints further restrict movement.

These flags do not depend on fragment tags. Global optimisation reserves tags
0–9 and uses IDs >= 10 for ordinary fragments. See
{ref}`population settings <global-optimisation-population>` for migration.

## selecting bottom or top atoms

`zbot N` and `ztop N` select a number of atoms, rather than a number of layers
or atoms below or above a height threshold. Selection is evaluated on the
structure supplied to the component.

For a nonperiodic z axis, these selectors sort Cartesian z coordinates. For
a periodic z axis, they sort fractional z coordinates with the default wrapping
interval [-0.1, 0.9). You can specify an alternative interval:

```yaml
group: "zbot 4 0.0 1.0"
```

Bounds must be finite and span exactly one fractional cell. The lower bound
is included and the upper bound maps to the lower one. Intervals shifted by
multiple cells, such as `[2.9, 3.9)`, are supported, as are atomic coordinates
outside the primary cell. Wrapping changes only the coordinates used to rank
atoms; it does not move the structure. For a nonperiodic z axis, selection uses
the original Cartesian z coordinates. Counts must be non-negative integers;
zero selects no atoms. Supply either a count alone or a count and both bounds.

The two extra values control fractional-coordinate wrapping; they do not
define a spatial filter. Choose the wrapping interval to match the slab's
placement in the cell, and verify which atoms are selected, especially if the
slab crosses a periodic boundary. For tilted cells, fractional z follows the
cell coordinates rather than Cartesian height.

## fixing atoms in an executor

Put `constraints` under `executor.parameters.setup`:

```yaml
potential:
  provider: emt
executor:
  provider: ase
  method: min
  parameters:
    setup:
      constraints:
        - name: fix_atoms
          group: "zbot 4"
    stop:
      fmax: 0.05
      steps: 100
```

Only `fix_atoms` is supported. Its `group` uses the selectors above; multiple
entries freeze their union. For example, `group: "id 1:4"` selects the first four
atoms regardless of position. Spatial expressions such as `zbot` resolve on each
calculation's input, then retain those indices throughout relaxation and restart.

Omitting `constraints` preserves constraints supplied by the input or population.
An explicit list replaces them; `constraints: []` freezes no atoms. In population
searches the runtime selection must include all atoms frozen by
`population.search_space.constraints`.

Flat runtimes can put `constraints` directly under `executor.parameters`.
For one `fix_atoms` entry, the compatible runtime shorthand is:

```yaml
setup:
  constraint: "zbot 2"
```

This is equivalent to `constraints: [{name: fix_atoms, group: "zbot 2"}]` under
`setup`, with the same selection, restart, and population-superset checks.
Do not specify both keys. `constraint: null` retains the behaviour of omission.

`fix_atoms` freezes all three position components, not the simulation cell.
For distance restraints, see {doc}`computations/ni111-water-restraint`; for cell
degrees of freedom, see {doc}`computations/tasks/cell-relaxation`.
