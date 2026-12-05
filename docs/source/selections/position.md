# Position filter

The `position` selector keeps a whole structure only when **every atom in the
chosen group** is within the given coordinate range. It filters frames rather
than moving, removing, or restraining atoms. Use it before descriptor sampling
and expensive reference calculations to exclude unwanted surface crossings or
large vacuum excursions.

```yaml
selection:
  - method: position
    group_expression: "symbol H"
    component: z
    coordinate_system: fractional
    range: [0.35, 0.70]
    wrap: [0.0, 1.0]
```

This checks fractional z after wrapping periodic axes into `[0, 1)`. An atom
at fractional z `1.02` is checked at `0.02` and rejects the entire frame. An
equivalent periodic image at `1.50` is checked at `0.50` and passes. Wrapping
does not modify the input positions or cell. Nonperiodic axes are never wrapped.

| Parameter | Meaning |
| --- | --- |
| `group_expression` | Standard atom group expression, evaluated separately on each original frame. Default `null` selects all atoms. |
| `component` | `x`, `y`, or `z` (default `z`). In fractional mode these are the first, second, and third lattice coordinates. |
| `coordinate_system` | `cartesian` (default, Å) or `fractional` (dimensionless cell coordinates). |
| `range` | Required `[lower, upper]`, two finite numbers with `lower <= upper`. Both endpoints are included, with a `1e-12` numerical tolerance. |
| `wrap` | `true` (default) means `[0, 1)`; `false` disables wrapping; `[lower, upper]` sets a fractional interval spanning exactly one cell. |

Wrapping happens in fractional coordinates before conversion back to Cartesian
coordinates when `coordinate_system: cartesian`. The full cell matrix is used,
including tilted cells. Fractional coordinates and periodic wrapping require a
finite, nonsingular three-dimensional cell. Cartesian filtering without periodic
wrapping can be used without a cell.

Empty groups and nonfinite group coordinates reject the frame and are counted
in the filter log. This includes empty structures: they do not pass by default.
Malformed configurations or unusable cells raise an error. The filter respects
previous selections and supports ragged trajectory arrays. It does not apply a
selection count or support `group_by`. Like other selectors, it reuses its
selection cache; use a fresh selection directory after changing the filter.

Choose a group independent of the height being tested. For example, using a
height-based region in the group expression can omit the escaped atoms that
the filter should detect. Use stable IDs, tags, or chemical symbols instead.
For a fixed-order 244-atom system whose last 48 atoms are the original water
atoms, `group_expression: "id 197:244"` checks both their oxygen and hydrogen
atoms (IDs are one-based and inclusive). This tracks original atoms even after
dissociation, not dynamically identified water molecules.

The example bounds are specific to a slab with its water layer around fractional
z `0.51`; choose bounds from the actual cell and substrate. To keep atoms close
to an absolute height rather than a fraction of a changing cell, use Cartesian
coordinates and an Å range. For an interval crossing the wrapping seam, choose
a shifted one-cell `wrap` interval that makes the desired region contiguous;
a reversed `range` is not interpreted as a union.
