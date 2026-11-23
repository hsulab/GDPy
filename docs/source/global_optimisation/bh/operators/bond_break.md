(sampling-operator-bond-break)=

# `bond_break`

Break one bond by moving a single selected atom:

```yaml
- method: bond_break
  particles: [H]
  bond: [O, H]
  cutoffs: [0.8, 1.2]
  covalent_ratio: [0.8, 1.2]
```

`particles` lists eligible element symbols. Each proposal moves exactly one
atom; molecular formulas such as `H2O`, `HO` or `H2` are not accepted.
For HO–H, selecting `[H]` moves one H and leaves HO stationary. No additional
moving-fragment argument is needed.

The selected atom must have exactly one connected neighbor: the atom at the
other end of the bond. Breaking must leave the moving atom isolated. An atom
with additional bonds is skipped, so the operator never carries a fragment
or stretches its remaining bonds. Fixed atoms and substrate atoms cannot move.
If both endpoints are eligible terminal atoms, either orientation is equally
likely; only one atom moves.

This operator only separates the selected atom. Use {doc}`bond_form` for a
later attachment. Relaxation and acceptance occur between the two hops.

## distance rules

`bond` accepts an unordered element pair, such as `[O, H]` or `O-H`.
`cutoffs` is an inclusive candidate-distance window (default `[0.0, 3.5]` Å).
`covalent_ratio` defaults to `[0.8, 1.2]`. Bounds must be finite, with
`0 <= min_cutoff < max_cutoff` and `0 < lower_ratio < 1 < upper_ratio`.

For covalent-radius sum `R`, breaking requires
`lower_ratio * R <= d <= upper_ratio * R`, within the search window.
The selected atom moves to `1.25 * upper_ratio * R` with an angular perturbation
of up to 10 degrees. The default O–H target is 1.455 Å; target distances need
not lie inside `cutoffs`. Periodic distances use the minimum image, and aliased
target distances are rejected.

Collision checks use the lower ratio for minimum separations to other atoms.
Detached atoms are allowed by default; `allow_isolated: false` enables the usual
neighbor requirement. Constraints must expose `get_indices()`.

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

## standalone geometry

`gdpx.structures.geometry.bond_change.break_bond(atoms, rng, particles=["H"],
bond="O-H")` edits coordinates and tags in place and returns an event plus a
diagnostic. Failed attempts or exceptions restore edits; successful edits stay
in place. Atom order, constraints, calculator and metadata remain unchanged.
The caller decides whether to keep the trial and record its event.
`find_bond_break_candidates` enumerates candidates on reconciled tags.

See {ref}`bh-tio2-water-bond-change` for a water dissociation example.
