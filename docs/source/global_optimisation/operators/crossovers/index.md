(ga-crossovers)=

# crossovers

Crossovers create an offspring from two selected parents.

| Method | Description |
| --- | --- |
| `cut_and_splice` | Divides two parents with a random plane and joins material from opposite sides. It supports fixed or variable cells and can preserve tagged molecular fragments. |

`cut_and_splice` is the only supported crossover method, including for isolated
clusters, supported structures, and bulk systems.

Crossover selects the `active` group from `population.search_space.groups`,
excluding frozen atoms. An explicit `group` expression can narrow this selection.
Atoms outside the selected group are retained from the first parent. No `n_top` setting is required or accepted.

Active atoms have `is_substrate: false`. Fragment
identity remains controlled by the effective `search_unit_kind`: with `molecule`, a
selection must include complete tagged fragments. The standard multi_move and mirror
mutations use the same group-selection policy.

For isolated clusters, always set `system.periodic: true` and
`system.search_units.kind: molecule`, using a periodic cell with sufficient
vacuum. Give each independent atom its own positive tag; atoms in a molecular
fragment share a positive tag. This preserves fragment identity without grouping
atoms by their parent of origin.

Before pairing supported candidates, GA compares the entire substrate (environ
and buffer): atom identity/order, role flags, cell/PBC, and maximum displacement.
`strategy.substrate.distance_tolerance` defaults to 0.20 Å. Incompatible pairs
fall back to another selection or mutation. Default active-only crossover retains
the first parent’s current substrate; it does not reset it to the initial reference.
