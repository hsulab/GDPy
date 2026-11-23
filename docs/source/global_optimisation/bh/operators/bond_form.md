(sampling-operator-bond-form)=

# `bond_form`

Move one isolated atom onto a stationary acceptor:

```yaml
- method: bond_form
  particles: [H]
  bond: [O, H]
  acceptor_group: "index 45 123"
  cutoffs: [1.2, 3.5]
  covalent_ratio: [0.8, 1.2]
```

`particles` lists eligible element symbols. Each proposal moves exactly one
positive-tag atom in the operator's region. It must be isolated under the
current connectivity policy. A bonded H is skipped, including surface-bound H;
the operator never pulls a whole molecule or fragment along. Molecular formulas
such as `HO` or `H2` are not accepted. The acceptor and every other atom stay
stationary. Acceptors may lie outside the moving atom's region but must lie within the
operator scope (`active` by default).

`acceptor_group` uses existing atom-group expressions: zero-based `index`,
one-based `id`, `symbol`, `tag`, and their supported combinations. For example,
`` "symbol O and index 45 123" `` selects those oxygen atoms. Groups are
evaluated on the current reconciled structure. `None` allows all compatible
stationary atoms within scope. An empty selection permits no formation moves; there is no
fallback to another site. Invalid expressions or out-of-range indices raise
an error without retaining trial edits.

The selected bond elements, search window and connectivity still restrict
eligible pairs. The acceptor cannot be the moving atom. This operator never
breaks an existing bond. Use {doc}`bond_break` for atom separation.

## distance rules

`bond` accepts an unordered element pair, such as `[O, H]` or `O-H`.
`cutoffs` is an inclusive candidate-distance window (default `[0.0, 3.5]` Å).
`covalent_ratio` defaults to `[0.8, 1.2]`. Bounds must be finite, with
`0 <= min_cutoff < max_cutoff` and `0 < lower_ratio < 1 < upper_ratio`.

For covalent-radius sum `R`, formation requires `d > upper_ratio * R`, within
the search window. Connectivity uses `upper_ratio * R`; the moving atom must
have no connected neighbors. It is placed at distance `R` from the acceptor in
a random direction. The default O–H target is 0.97 Å; target distances need not
lie inside `cutoffs`. Periodic distances use the minimum image, and aliased
target distances are rejected.

Collision checks use the lower ratio for minimum separations to other atoms.
`allow_isolated` defaults to `true`. Fixed atoms cannot move, and constraints
must expose `get_indices()`.

See {ref}`bond-operator-history` for shared tag reconciliation, acceptance,
history and restart requirements.

## standalone geometry

`gdpx.structures.geometry.bond_change.form_bond(atoms, rng, particles=["H"],
bond="O-H", acceptor_group="index 45 123")` edits coordinates and tags in place
and returns an event plus a diagnostic. Failed attempts or exceptions restore
edits; successful edits stay in place. Atom order, constraints, calculator and
metadata remain unchanged. The caller decides whether to keep the trial and
record its event. `find_bond_form_candidates` enumerates candidates on reconciled
tags.

See {ref}`bh-tio2-water-bond-change` for a water recombination example.
