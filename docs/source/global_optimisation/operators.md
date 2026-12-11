(ga-operators)=

# operators

GA operators control how gdpx recognises duplicate structures, combines
parents, and modifies offspring. Population comparison is configured under
`system.comparator`; `strategy.operators` contains crossover and mutation. See the
shared {ref}`global-optimisation-population` reference.

```yaml
system:
  comparator:
    method: interatomic_distance
strategy:
  operators:
    crossover:
      method: cut_and_splice
    mutation:
      - method: multi_move
        probability: 1.0
      - method: cluster_rotation
        probability: 0.5
```

When several mutations are configured, `probability` gives their relative selection
weights. Builder-derived values such as minimum bond distances, the substrate,
and the number of optimised atoms are supplied to compatible operators
automatically. Periodicity and default fragment handling are configured as
`system.periodic` (default `true`) and `system.search_units.kind`
(default `molecule`). Use `kind: atom` for atom-wise operations.

Fragment preservation is enforced during operator setup: operators that cannot
guarantee it are rejected when their effective `search_unit_kind` is `molecule`.
Each crossover or mutation can override the system default using
`search_unit_kind: atom` or `molecule`. For example, an atom-wise
{ref}`mirror <ga-mirror-mutation>` can set `search_unit_kind: atom` locally.
Molecule-wise operators require explicit seed tags. Their grouping settings do
not constrain bonds during relaxation. GA currently rejects
`system.search_units.connectivity.rebuild: true`; automatic connectivity
rebuilding is documented in the {doc}`BH operator guide <bh/operators/index>`.
Operators default to `scope: active`. Use `buffer` or `"active or buffer"`
to include buffer atoms; environ is excluded. `group` remains a compatibility alias.
The old per-operator key `use_tags` is still rejected.

The standard GA operator interfaces are gdpx-owned implementations inspired
by the algorithms and configuration surface in ASE-GA 1.0.3. They use explicit
NumPy `Generator` streams; gdpx does not import the legacy `ase.ga` package at
runtime.

```{toctree}
:maxdepth: 2
:titlesonly:
:includehidden:

operators/comparators/index
operators/crossovers/index
operators/mutations/index
```

## proposal restraints and connectivity

GA proposal operators inherit `close_atomic_contact` and `geometric` defaults
from {ref}`population settings <global-optimisation-population>`.
Set `restraints: []` to disable offspring geometry checks. Builder distance settings do not enable
operator restraints. Checks include retained environment atoms.

Cluster mutations use `connectivity.bond_scale` and `bond_overrides` for their
local graphs, inheriting system search-unit bond settings. `graph_neigh_ratio`
is replaced by connectivity. Bounce uses `repulsion_ratio` for constructing its
displacements; soft mutation retains its surrogate-model `rcut`. These proposal
parameters are independent of optional restraints.
