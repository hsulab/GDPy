"""Check builder chemistry and seed structures before starting calculations."""
from collections import Counter

import numpy as np
from ase import Atoms

from gdpx.structures.geometry.composition import CompositionSpace
from .construction import reconcile_cell


def signatures(composition, substrate, molecular):
    """Describe every permitted composition without sampling a single count."""
    result = set()
    for fragments in CompositionSpace(composition).iter_fragments():
        atoms = substrate.copy() if substrate is not None else Atoms()
        tag = max(9, int(max(atoms.get_tags(), default=9)))
        for fragment in fragments:
            tag += 1
            fragment.set_tags(tag)
            atoms += fragment
        result.add(signature(atoms, molecular))
    return result


def signature(atoms, molecular):
    numbers = tuple(sorted(Counter(atoms.numbers).items()))
    if not molecular:
        return numbers, ()
    tags = atoms.get_tags()
    # The substrate support is distinct; positive tag labels need not be consecutive.
    from gdpx.structures.roles import substrate_mask, role_arrays
    support_mask = substrate_mask(atoms)
    roles = role_arrays(atoms)
    support = tuple((int(n), bool(b)) for n, b in zip(atoms.numbers[support_mask],
        roles['is_buffer'][support_mask] if roles is not None else []))
    particles = tuple(sorted(tuple(sorted(atoms.numbers[(tags == tag) & ~support_mask]))
                             for tag in np.unique(tags[~support_mask])))
    return numbers, (support, particles)


def check_signature(atoms, expected, molecular, source):
    if not expected:
        return
    actual = signature(atoms, molecular)
    if actual[0] not in {item[0] for item in expected}:
        raise ValueError(f"{source}: atomic numbers/counts ({atoms.get_chemical_formula()}) "
                         "do not match the configured composition and substrate.")
    if actual not in expected:
        raise ValueError(f"{source}: particle tags do not match the configured composition "
                         "and substrate; use explicit substrate/buffer arrays and fragment tags >= 10.")


def check_layout(atoms, templates, source):
    """Check the actual arrays, rather than permutation-invariant composition."""
    matching_counts = [template for template in templates
                       if sorted(template.numbers) == sorted(atoms.numbers)]
    if not matching_counts:
        return  # Different allowed compositions may have different layouts.
    matching_numbers = [template for template in matching_counts
                        if np.array_equal(template.numbers, atoms.numbers)]
    if not matching_numbers:
        raise ValueError(f"{source}: atomic-number order differs from the builder template; "
                         "check seed atom ordering and sort_by_tags.")
    from gdpx.structures.roles import role_arrays
    if not any(np.array_equal(template.get_tags(), atoms.get_tags()) and
               all(np.array_equal(role_arrays(template)[key], role_arrays(atoms)[key])
                   for key in ('is_substrate', 'is_buffer')) for template in matching_numbers):
        raise ValueError(f"{source}: tag array differs from the builder template; "
                         "check seed tags and sort_by_tags.")


def preflight_builders(policy):
    """Check direct seeds against deterministic builder output templates."""
    space = policy.construction
    molecular = policy.use_fragments
    global_composition = space.definition.get('composition')
    expected = (signatures(global_composition, space.substrate, molecular)
                if global_composition is not None else set())
    templates_by_builder = {}
    checked = []
    for name, builder in policy.builders.items():
        if builder.name != 'random_structure_improved':
            continue
        source = f"Preflight builder {name!r} templates"
        try:
            templates = builder.build_templates()
            if not templates:
                raise ValueError('No output templates were produced.')
            for atoms in templates:
                space.prepare_candidate(atoms)
                # Template positions are meaningless: do not resolve spatial selections.
                policy.validate_candidate(atoms, 'template', resolve_search_space=False)
                checked.append((source, atoms))
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{source}: {exc}") from exc
        templates_by_builder[name] = templates

    if global_composition is None:
        expected = {signature(atoms, molecular) for templates in templates_by_builder.values()
                    for atoms in templates}

    # Builders that produce the same composition must agree on its array layout.
    layouts = {}
    for name, templates in templates_by_builder.items():
        for atoms in templates:
            key = signature(atoms, molecular)
            if key in layouts:
                other_name, other = layouts[key]
                check_layout(atoms, [other], f"Preflight builders {name!r} and {other_name!r}")
            else:
                layouts[key] = name, atoms

    # Read every selected seed, including those not needed in the initial allocation.
    for name, builder in policy.builders.items():
        if builder.name != 'direct':
            continue
        for index, seed in enumerate(builder.run()):
            atoms = seed.copy()
            source = f"Preflight builder {name!r} seed {index}"
            try:
                space.prepare_candidate(atoms)
                policy.validate_candidate(atoms, 'structure', reset_search_space=True)
                check_signature(atoms, expected, molecular, 'structure')
                for random_name, templates in templates_by_builder.items():
                    check_layout(atoms, templates, f"Compared with builder {random_name!r}")
                checked.append((source, atoms))
            except ValueError as exc:
                raise ValueError(f"{source}: {exc}") from exc

    # Without a declared cell, fixed-cell sources still need to agree with one another.
    # Bulk builders may intentionally provide variable cells through their local settings.
    if space.cell_spec is None and space.substrate is None and not any(
            builder.name == 'random_bulk' for builder in policy.builders.values()):
        reference = next(((source, atoms.cell.copy()) for source, atoms in checked
                          if atoms.cell.rank == 3), None)
        if reference is not None:
            reference_source, cell = reference
            for source, atoms in checked:
                try:
                    reconcile_cell(atoms, cell, policy.periodic)
                except ValueError as exc:
                    raise ValueError(f"{source}: cell conflicts with {reference_source}; "
                                     "fixed-cell seeds and builders must agree.") from exc
