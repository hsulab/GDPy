(global-optimisation-population)=

# population

The population retains the best distinct, eligible structures from the search
history. All global optimisation methods share the following `population`
configuration:

```{code-block} yaml
:caption: Minimal configuration

population:
  search_space:
    periodic: false
    composition: {Cu: 8}
    cell: [8.0, 8.0, 8.0]

  search_size:
    # Default: random_structure_improved places the composition
    # in search_space.cell or the cell inherited from the substrate.
    initial:
      total_size: 20
    # The strategy produces new structures during the search.
    generation:
      total_size: 4
    retained: 8
```

This example starts from 20 Cu₈ clusters, retains up to 8 distinct candidates,
and sets the generation size to 4. Combine this section with
`method: global_optimisation`, a `strategy`, and a calculation `runtime`;
see the {doc}`global optimisation guide <index>` for a complete input.

```{raw} html
<details>
<summary>Full population configuration</summary>
```

```{code-block} yaml
:caption: Full configuration

population:
  objective:
    target: energy

  search_space:
    periodic: false
    composition: {Cu: 8}
    cell: [20.0, 20.0, 20.0]
    substrate: null
    constraints: []
    groups:
      active: "not tag 0"
      buffer: null
      environ: "tag 0"
    particles:
      kind: molecule
      connectivity:
        rebuild: false
        bond_scale: 1.2
        bond_overrides: {}
    restraints:
      - name: geometric
        covalent_ratio: [0.8, 2.0]
        allow_isolated: false
    thanos:
      - name: contact_count
        pair: [Cu, Cu]
        max: 0
        distance: {min: 0.0, max: 1.5}
        scope: all_atoms

  search_size:
    # Default: random_structure_improved places the composition
    # in search_space.cell or the cell inherited from the substrate.
    initial:
      total_size: 20
      builder_allocations:
        - builder: random
          size: 20
    # The strategy produces new structures during the search.
    generation:
      total_size: 4
    retained: 8

  fitness:
    # q = -objective; x = (q - min(q)) / (max(q) - min(q)).
    # base_fitness = 0.5 * (1 + tanh(steepness * (x - midpoint))).
    # fitness = base_fitness / (1 + n_sim)^similarity_exponent
    #                        / (1 + n_part)^participation_exponent.
    method: tanh+s+p
    steepness: 2.0
    midpoint: 0.5
    similarity_exponent: 0.5
    participation_exponent: 0.5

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

```{raw} html
</details>
```

## objective

`objective.target` defines the quantity to minimise; the default is `energy`.
For `formation_energy`, set reference energies per tagged species under
`objective.chemical_potentials`:

```yaml
population:
  objective:
    target: formation_energy
    chemical_potentials:
      Cu: -3.5
      O: -2.0
```

These reference values are illustrative, in eV per species. Formation energy is
`E - sum(n_i * mu_i)`, without per-atom normalisation. GA also supports
`cohesive_energy`, which counts individual elements instead of tagged species.
Legacy `strategy.objective` remains accepted; do not specify both locations.

## search_space

### periodic

`periodic` controls whether builders and population comparisons use periodic
boundary conditions. It defaults to `true`. Set it to `false` for isolated
clusters, as in this example.

### composition

`composition` defines particles to generate. With a `substrate`, these particles
are added to the support; without one, they form the complete structure.
Builders inherit these settings unless overridden locally.

### cell

`cell` defines the simulation cell. A substrate supplies its cell when this is
omitted. If both are supplied, a missing substrate cell is filled without scaling
positions; an existing cell must match. Direct builders load complete candidates
and use the same cell checks, without adding the substrate again.

For bulk generation, `cell` can instead specify `volume` and `bounds` for
`random_bulk`. Runtime settings control cell relaxation.

### substrate and constraints

The supplied `substrate` must have no tags or all-zero tags; nonzero tags raise
an error. Generated particles use nonzero tags.

`constraints` defaults to `[]`. With a substrate, `fix_atoms` freezes
selected substrate atoms throughout the search:

```yaml
population:
  search_space:
    substrate: substrate.xyz
    constraints:
      - name: fix_atoms
        group: "zbot 2"
```

The {doc}`group expression <../groups-and-constraints>` is evaluated once on the
original substrate. Even spatial selections such as `zbot` become fixed atom
indices; they are not reevaluated after relaxation. Constrained atoms must belong
to the substrate (`environ`). Complete seed structures must retain the substrate
first, in its original atom order.

If runtime `executor.parameters.setup.constraints` is omitted, these indices are supplied
automatically. An explicit runtime constraints list takes precedence and must include
all population-frozen atoms; it may freeze additional atoms. SA simulation and
minimisation must select the same indices. Runtime selections are resolved on
each calculation's input and retained through relaxation and calculation restart.

Before submission and after evaluation, frozen atoms are checked against their
original positions with a tolerance of 10⁻⁶ Å, allowing periodic wrapping. Changed
identity, cell, periodicity, or frozen positions raise an error; coordinates are
never repaired silently. The saved reference is also checked on search restart.

### particles

`particles.kind` selects `atom` for individual atoms or `molecule` (default)
for tagged groups. Connectivity controls bond detection and optional tag
rebuilding independently of geometric restraints.

See the {doc}`BH <bh/operators/index>` and {doc}`GA <operators>` operator guides
for operator overrides, supported particle kinds, and connectivity rebuilding.

### groups

`groups` is optional and documents fixed roles; alternative definitions are rejected.

| Group | Selection | Search behaviour |
| --- | --- | --- |
| `active` | `not tag 0` | Selected by default by operators and structural comparators. |
| `buffer` | `null` (empty) | Reserved; currently contains no atoms. |
| `environ` | `tag 0` | Retained without direct modification by proposals. |

:::{note}
Tag substrate atoms zero and searched atoms nonzero. Runtime constraints control
mobility: unconstrained environ atoms can move during relaxation.
:::

### restraints

Builders and operators inherit `restraints` from the search space. The geometric
entry shown above is the default. A local list replaces the inherited list;
`restraints: []` disables it. These checks apply before evaluation.

### thanos

`thanos` excludes evaluated candidates from the retained population. It does not
constrain relaxation. See {doc}`population/thanos` for extinction rules.

## search_size

### retained

`retained` is the maximum number of distinct, eligible candidates kept
for selection. Here, the population retains up to 8 candidates, ranked by
`strategy.objective`, for example by energy or formation energy.

The population draws from the search history, so good structures can survive
across generations. It can be smaller than its capacity when too few distinct,
eligible candidates are available. Evaluated candidates remain in the database
even when they are not retained.

### initial

`initial.total_size` is the number of starting structures. Each entry in
`initial.builder_allocations` names a `builder` and the number of structures
(`size`) it supplies. Allocation sizes must sum to `total_size`; omitting
`builder_allocations` assigns the full initial size to the sole builder.
Multiple builders require explicit allocations. These structures are evaluated before filling the
first retained population.

### generation

`generation.total_size` controls the amount of new search work launched per
generation. The strategy determines how this size is used and how candidates
are selected from the retained population. New results are considered alongside
earlier candidates when the population is refreshed.

The initial, retained, and generation sizes must be positive integers but need
not be equal. If omitted, `retained` defaults to `generation.total_size`.
For the search cycles, see {doc}`genetic algorithm <genetic-algorithm>`,
{doc}`basin hopping <basin_hopping>`, or
{doc}`simulated annealing <simulated-annealing>`.

## fitness

`fitness` controls selection probabilities for GA parents and BH/SA chain starts.
Choose `tanh`, `tanh+s`, `tanh+p`, or `tanh+s+p` (default), where `s` penalises
similarity and `p` penalises GA pairing participation. See {doc}`population/fitness`
for the equations and parameters. Retained-population ranking and strategy
acceptance remain based on the objective.

## builders

`builders` defines reusable construction recipes. Initial allocations and strategy
settings, such as GA completion, refer to these builders by name.

Omit `builders` to create a `random` builder from `search_space.composition`,
`cell`, and `substrate`. Fixed cells use `random_structure_improved`, placing
particles throughout the cell; variable-cell settings use `random_bulk`.
A substrate supplies the cell if omitted. Set an explicit builder `region`
to restrict placement, for example to the space above a surface.

In the full example, `random` inherits the Cu₈ composition and 20 Å cell from `search_space`.
Its `region` places particles in a sphere of radius 3 Å centred at
`[10, 10, 10]` Å. See the {doc}`builder guide <../builders/index>` for other
generators and {doc}`genetic-algorithm` for completion settings.

Before calculations, GDPy checks every direct seed against the output templates
of `random_structure_improved` builders. Atomic-number order, tags, periodicity,
and cells must match; positions are ignored. Templates use the builder's sorting
settings without random placement. Errors identify the builder and seed.

## comparator

`comparator` determines whether structures are similar, preventing duplicates
from filling the population. This example selects `interatomic_distance`.
A larger retained pool leaves room for more distinct structures, but cannot
create diversity if the search has found only similar candidates.
See the {doc}`comparator guide <operators/comparators/index>` for available
methods and their settings.

Structural comparators default to `active`. Use `group_expression` to select
a different group:

```yaml
population:
  comparator:
    method: interatomic_distance
    group_expression: "active or environ"
```

An explicit comparator selection replaces the default active selection, so it
can include environ or frozen reference atoms. Energy comparisons
continue to use the complete candidate energy.

Population membership is rebuilt using this simplified Python logic:

```{code-block} python
:caption: Python

retained = []
# Higher objective scores are better; history contains eligible candidates.
ranked = sorted(history, key=objective_score, reverse=True)
for candidate in ranked:
    duplicate = any(
        same_composition(candidate, other)
        and comparator.looks_like(candidate, other)
        for other in retained
    )
    if not duplicate:
        retained.append(candidate)
    if len(retained) == retained_size:
        break
```

The objective determines the order; the comparator decides similarity. Because
better candidates are visited first, a later similar candidate is skipped.
Different compositions are treated as distinct. Skipped candidates remain in
the database, and the retained pool can be smaller than `retained` if there
are not enough distinct candidates.

```{toctree}
:maxdepth: 1
:hidden:

population/fitness
population/thanos
```
