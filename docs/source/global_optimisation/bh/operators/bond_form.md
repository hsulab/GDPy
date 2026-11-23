(sampling-operator-bond-form)=

# `bond_form`

Move one selected atomic particle toward a stationary site:

```yaml
- method: bond_form
  particles: [H]
  attach:
    group: "symbol O"
    radius_scale: [1.0, 1.0]
  cutoffs: [0.0, 3.5]
  restraints:
    - name: geometric
      allow_isolated: true  # Permit particles without external contacts.
```

`particles` selects existing search particles within the operator's scope and
region. An H particle remains eligible when bonded to substrate oxygen.
Selection uses its particle identity, not whether it has bonded neighbors.
A tagged `H2O` particle is not selected by `[H]` in molecule mode.
Only atomic particles are supported; the selected atom moves and all other
atoms stay stationary. Its old bonds may break during this move.

## attach

`attach.group` selects stationary sites, intersected with operator scope
(`active` by default). Use `scope: "active or buffer"` to include buffer sites.
Sites can be fixed by runtime constraints and can lie outside the moving
particle's region. The moving atom and sites already bonded to it are excluded.

Group expressions support `symbol`, zero-based `index`, one-based `id`, `tag`,
and boolean combinations. For example, `"symbol O and index 45 123"` selects
those oxygen sites. Omitting `group` permits all sites in scope. An empty
selection skips the proposal without falling back to other sites.
`attach.method` defaults to `sites`, the only supported method for formation.

`bond`, `acceptor`, and `acceptor_group` are no longer accepted. The selected particle and
site determine the endpoint elements.

## distance rules

`cutoffs` bounds the initial particle–site distance in Å (default `[0.0, 3.5]`).
The pair must initially be farther apart than its `connectivity` bond cutoff. Other bonds do not exclude the particle.

`attach.radius_scale` multiplies that radius sum to set the target distance.
Its default `[1.0, 1.0]` gives a fixed distance: 0.97 Å for O–H. A range samples
uniformly in shell volume, with an isotropic direction. Bounds must satisfy
`0 < inner <= outer`. A trial must also lie within the pair-specific
connectivity cutoff to form the target bond.
Periodic distances use the minimum image; aliased target distances are rejected.

Optional geometric `restraints` check collisions and isolation. Fixed particles cannot move;
fixed sites are allowed. Invalid and rejected proposals restore coordinates
and metadata. Tags stay unchanged during the proposal. The search engine reconciles them
after relaxation only when system connectivity rebuilding is enabled.

See {ref}`bond-operator-history` for acceptance, history and restart requirements,
and {ref}`bh-tio2-water-bond-change` for a water recombination example.
