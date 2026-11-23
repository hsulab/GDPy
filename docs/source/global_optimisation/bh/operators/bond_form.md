(sampling-operator-bond-form)=

# `bond_form`

Move one selected atomic particle toward a stationary acceptor:

```yaml
- method: bond_form
  particles: [H]
  acceptor:
    group: "symbol O"
    radius_scale: [1.0, 1.0]
  cutoffs: [0.0, 3.5]
  covalent_ratio: [0.8, 1.2]
```

`particles` selects existing search particles within the operator's scope and
region. An H particle remains eligible when bonded to substrate oxygen.
Selection uses its particle identity, not whether it has bonded neighbors.
A tagged `H2O` particle is not selected by `[H]` in molecule mode.
Only atomic particles are supported; the selected atom moves and all other
atoms stay stationary. Its old bonds may break during this move.

## acceptor

`acceptor.group` selects stationary sites, intersected with operator scope
(`active` by default). Use `scope: "active or buffer"` to include buffer sites.
Sites can be fixed by runtime constraints and can lie outside the moving
particle's region. The moving atom and sites already bonded to it are excluded.

Group expressions support `symbol`, zero-based `index`, one-based `id`, `tag`,
and boolean combinations. For example, `"symbol O and index 45 123"` selects
those oxygen sites. Omitting `group` permits all sites in scope. An empty
selection skips the proposal without falling back to other sites.
`acceptor.method` defaults to `sites`, the only supported method for formation.

`bond` and `acceptor_group` are no longer accepted. The selected particle and
acceptor determine the endpoint elements.

## distance rules

`cutoffs` bounds the initial particle–site distance in Å (default `[0.0, 3.5]`).
The pair must initially be farther apart than the upper `covalent_ratio` times
the sum of its ASE covalent radii. Other bonds do not exclude the particle.

`acceptor.radius_scale` multiplies that radius sum to set the target distance.
Its default `[1.0, 1.0]` gives a fixed distance: 0.97 Å for O–H. A range samples
uniformly in shell volume, with an isotropic direction. Bounds must satisfy
`0 < inner <= outer < upper covalent_ratio` so the target forms a bond.
Periodic distances use the minimum image; aliased target distances are rejected.

Collision checks use the lower `covalent_ratio` against every other atom.
`skip_distance_check` disables collision filtering. Fixed particles cannot move;
fixed acceptors are allowed. Invalid and rejected proposals restore coordinates
and metadata. Tags stay unchanged during the proposal and are reconciled after
relaxation by the search engine.

See {ref}`bond-operator-history` for acceptance, history and restart requirements,
and {ref}`bh-tio2-water-bond-change` for a water recombination example.
