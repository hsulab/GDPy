(bh-operators)=

# operators

Basin hopping uses structural proposals to search for low-energy minima.
Configure them under `strategy.operators`, with `temperature` and any chemical
potentials on each operator. With a minimization runtime, valid trials are
relaxed before chain acceptance. The population is not an equilibrium sample,
so these search recipes do not require detailed balance with respect to a
finite-temperature ensemble.

BH also supports the six {ref}`MC operators <sampling-operators>`: `move`,
`rotate`, `swap`, `swap_type`, `biased_volume_exchange`, and `cavity_exchange`.
Their implementation and parameter names are shared. The methods below are
documented here for structure search; availability in the shared parser does
not establish suitability for equilibrium MC.

## operator scope

Operators default to `scope: active`. Use `scope: buffer` or
`scope: "active or buffer"` where supported. `environ` cannot be modified directly;
runtime constraints further restrict motion. The former `group` argument remains
an alias; conflicting `scope` and `group` values are rejected. Acceptor-site
filters are intersected with the operator scope.

## search units

Operators inherit `system.search_units.kind` and can override it with
`search_unit_kind: atom` or `search_unit_kind: molecule`. Molecule-wise proposals
act on tagged groups, which can be intact molecules, reactive fragments such as
OH, or single atoms. They require explicit seed tags.

For `multi_move`, `multi_swap`, `move`, `rotate`, and `bounce`, `particles` is optional. Omit it
(or use null) to select all eligible particles in the operator's group, which
defaults to active. A list filters that group by species. Rotation requires a
rotatable molecular group; bounce requires single-atom particles. Reaction and
exchange operators still require the species that define their operation.

`multi_move`, `multi_swap`, `move`, and `bounce` support atom-wise proposals, using element symbols
in `particles`; other BH operators currently reject atom-wise mode. For example,
this operator moves individual H atoms even with a molecule-wise system default:

```yaml
strategy:
  operators:
    - method: multi_move
      search_unit_kind: atom
      particles: [H]
      max_disp: 0.3
      fraction: 0.2
      temperature: 1000
```

An atom-wise override does not disable connectivity rebuilding. Proposal grouping
and post-relaxation tag assignment are independent.

## rebuilding search units

`connectivity.rebuild` defaults to `false`. When enabled for BH, fragment tags
are recomputed after initial relaxation and every evaluated trial, before
acceptance and storage. Chain starts reuse their already evaluated tags without
rebuilding. Other strategies currently reject enabled rebuilding.

`connectivity.bond_scale` defaults to `1.2` and multiplies the sum of ASE covalent radii.
A bond exists when its minimum-image distance is at most
`bond_scale * (radius_i + radius_j)`. `connectivity.bond_overrides` supplies absolute thresholds
in Å for unordered element pairs, replacing the scaled threshold. `O-H` and
`H-O` are equivalent keys. Scales and thresholds must be finite and positive.

Rebuilding uses the resolved `search_space.active` membership, whose default is
nonzero-tag atoms. Connectivity is built only between active atoms. Tags outside
active remain unchanged and their IDs are reserved against reuse. Active atoms
are included even when frozen; freezing controls motion, not this scope.
Explicitly active tag-0 atoms can receive positive tags. Search-space membership
stays fixed as tags change, including when a proton binds outside active.
Existing tags are retained by greatest overlap; split fragments receive fresh
tags. Connectivity does not infer charge states.

For molecule-wise reactive water moves, include products in `particles`, for
example `[H2O, HO, H, H3O]` (`HO` is ASE's formula for hydroxyl).

With rebuilding disabled, no post-relaxation tag reconciliation occurs.
System bond settings control rebuilding when enabled. Operators inherit those
bond settings for local graphs but can override them without changing tags.
Changing connectivity or effective operator grouping requires a new run.


## search operators

| Method | Proposal | Main settings |
| --- | --- | --- |
| {doc}`multi_swap` | Exchange disjoint particle pairs | `particles`, `fraction` (0.33) |
| {doc}`multi_move` | Displace a randomly selected subset of particles together | `particles`, `max_disp` (0.8 Å), `fraction` (0.4) |
| {doc}`bond_break` | Split a particle and move the detached fragment | `particles`, `detach`, `attach` |
| {doc}`bond_form` | Move one atomic particle to a stationary site | `particles`, `attach`, `cutoffs`, `connectivity` |
| {doc}`bounce` | Bias an atomic displacement along an axis | `particles`, required `direction` (`+x`, `-x`, `+y`, `-y`, `+z`, `-z`), `bias_ratio`, `max_disp`, `repulsion_strength` |
| {doc}`adsorbate_exchange` | Exchange adsorbates at configured sites | Exchange settings, required `anchors`; requires `use_ads: true` |

Builder composition ranges control initialization; they do not bound later
exchange moves.

```{toctree}
:hidden:
:maxdepth: 1

multi_move
multi_swap
bond_break
bond_form
bounce
adsorbate_exchange
```

## proposal settings and acceptance

`probability` is a relative operator-selection weight, not an acceptance
probability. `restraints` defaults to a `geometric` entry with
`covalent_ratio: [0.8, 2.0]` and `allow_isolated: false`.
Set `restraints: []` to disable collision and isolation checks. `connectivity` defines
chemical edges independently and inherits the system bond settings.
See {ref}`sampling-operator-shared-settings` for the schema.

For example, collective displacements before relaxation use:

```yaml
strategy:
  operators:
    - method: multi_move
      particles: [Cu]
      temperature: 600.0
      max_disp: 0.1
      fraction: 0.4
      probability: 1.0
      max_random_attempts: 100
```

Invalid proposals consume a hop and retain the current minimum. Rejected trials
also retain the current minimum, while evaluated candidates remain available
for population ranking. See {doc}`../../basin_hopping` for chain acceptance,
ranking, restart, and {ref}`move logs <bh-operator-logs>`.
