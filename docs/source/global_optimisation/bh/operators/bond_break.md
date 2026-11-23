(sampling-operator-bond-break)=

# `bond_break`

Split an active parent particle into two fragments. The first product stays in
place during the proposal; the second is translated rigidly away:

```yaml
- method: bond_break
  scope: active  # Default; use "active or buffer" to include buffer.
  particles: [H2O]
  products: [HO, H]
  bond: [O, H]  # Optional filter on the broken bond.
  acceptor:
    method: shell
    radius_scale: [1.5, 2.0]
  temperature: 1000
```

`particles` lists parent formulas. `products` gives exactly two formulas whose
combined composition must match each parent. The operator searches for bridge
bonds whose removal produces those fragments, sampling among valid orientations.
For example, `[HO, HO]` can split `H2O2` and move a whole hydroxyl fragment.
Ring bonds that do not separate the parent into two components are skipped.

The whole parent must be within the operator scope and region. Fixed atoms may
belong to the stationary product, but no fixed atom may belong to the moving
product. Runtime constraints determine subsequent relaxation; the stationary
product is not automatically frozen.

## acceptor

Omitting `acceptor` uses the shell shown above. Its center is the stationary
endpoint of the broken bond; the moving endpoint is sampled uniformly in shell
volume. Radii multiply the sum of the endpoint elements' ASE covalent radii.
All atoms in the moving product receive the same translation.

To place the moving endpoint near selected sites:

```yaml
  acceptor:
    method: sites
    group: "symbol O and index 45 123"
    radius_scale: [1.0, 1.2]
```

Sites are selected from `operator scope ∩ acceptor.group`, excluding the parent.
Omitting `group` permits all sites in scope; an empty intersection skips the
proposal. Sites may be fixed because they do not move. For sites, radii use the
site and moving endpoint elements; `[1.0, 1.2]` is the default. Placement near a
site does not guarantee formation of a bond.

Both methods reject reconnection to the stationary product and periodic aliases
of the target distance. Collision filtering uses the lower `covalent_ratio`.
`skip_distance_check` disables collision filtering, but not the split check.

## bond selection

`bond` optionally filters endpoint elements, accepting `[O, H]` or `O-H`.
`cutoffs` selects original bond lengths (default `[0.0, 3.5]` Å).
`covalent_ratio` defaults to `[0.8, 1.2]`; its upper ratio defines connectivity
for finding the split. Require finite bounds with `0 <= min < max` for cutoffs
and `0 < lower < 1 < upper` for covalent ratios. Shell radius bounds must be
finite and satisfy `0 < inner <= outer`.

Inputs without `products` retain the legacy behavior: `particles` lists the
elements of a single terminal atom to detach, and its target distance is
`1.25 * upper_ratio * covalent_radius_sum`. `acceptor` requires `products`.

(bond-operator-history)=

## tags, history and restart

Bond operators preserve composition and atom order. They target BH searches;
their biased proposals do not implement equilibrium reaction corrections.
Place them under `strategy.operators`, with independent `probability` weights
and `temperature` for acceptance.

Tags are reconciled after relaxation, including trials from other operators;
see the {doc}`operator guide <index>` for active scope and connectivity settings.
Invalid or rejected proposals restore their edits. Accepted and rejected
evaluated trials are both stored: `data.bond_change` records the operation,
oriented `[stationary, moving]` pair, moved indices, distances and tag edits;
`data.fragment_changes` records final connectivity.

All bond operators in a search must use the same upper covalent ratio. Mixtures
require atom-order-preserving operators: `bond_break`, `bond_form`, `rotate`,
`move`, `rattle` or `bounce`. Changing operator kind, arguments or geometry
version requires a new search directory. The former `method: bond_change` and
`moving_particles` argument are no longer supported.

## legacy standalone geometry

`gdpx.structures.geometry.bond_change.break_bond(atoms, rng, particles=["H"],
bond="O-H")` edits coordinates and tags in place and returns an event plus a
diagnostic. Failed attempts or exceptions restore edits; successful edits stay
in place. Atom order, constraints, calculator and metadata remain unchanged.
The caller decides whether to keep the trial and record its event.
`find_bond_break_candidates` enumerates candidates on reconciled tags.

See {ref}`bh-tio2-water-bond-change` for a water dissociation example.
