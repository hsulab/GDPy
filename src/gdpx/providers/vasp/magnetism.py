"""Resolve collinear initial moments in the input structure's atom order."""

from collections.abc import Mapping, Sequence
import math
from numbers import Real

from ase import Atoms
from ase.data import atomic_numbers

from gdpx.structures.groups.group import evaluate_group_expression, preprocess_group_expression


def _group_indices(atoms: Atoms, selector: str, context: str):
    try:
        # Validate leaves before set operations can hide an invalid atom ID.
        _, functions = preprocess_group_expression(selector)
        for function in functions:
            if any(i < 0 or i >= len(atoms) for i in function(atoms)):
                raise ValueError("Selected atom index is outside the input structure.")
        return evaluate_group_expression(atoms, selector)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise ValueError(f"{context}: {error}") from error


def resolve_magmom_init(atoms: Atoms, settings: Mapping | Sequence[float] | str) -> list[float]:
    """Resolve species/group maps, per-atom numbers, or string rules.

    String rules are separated by semicolons and default to zero. ``default``
    selects every atom; subsequent rules override earlier assignments. Selectors
    use GDPy's group syntax, including one-based ``id`` and zero-based ``index``.
    Values are finite scalar moments in Bohr magnetons, not Python expressions.
    """
    if isinstance(settings, Mapping):
        if all(isinstance(key, str) and key in atomic_numbers for key in settings):
            # Preserve the historical species-map fallback for unspecified species.
            return [settings.get(symbol, 1.0) for symbol in atoms.get_chemical_symbols()]
        moments = [0.0] * len(atoms)
        for selector, value in settings.items():
            context = f"magmom_init group {selector!r}"
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{context}: moment must be a finite scalar number.")
            try:
                moment = float(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{context}: moment must be a finite scalar number.") from error
            if not math.isfinite(moment):
                raise ValueError(f"{context}: moment must be a finite scalar number.")
            # Allow species shorthands alongside full selectors.
            group = f"symbol {selector}" if isinstance(selector, str) and selector in atomic_numbers else selector
            for index in _group_indices(atoms, group, context):
                moments[index] = moment
        return moments
    if isinstance(settings, Sequence) and not isinstance(settings, (str, bytes)):
        if len(settings) != len(atoms):
            raise ValueError(f"magmom_init requires {len(atoms)} numbers, one per atom; got {len(settings)}.")
        moments = []
        for index, value in enumerate(settings):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"magmom_init atom {index + 1}: expected a finite scalar number.")
            try:
                moment = float(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"magmom_init atom {index + 1}: expected a finite scalar number.") from error
            if not math.isfinite(moment):
                raise ValueError(f"magmom_init atom {index + 1}: expected a finite scalar number.")
            moments.append(moment)
        return moments
    if not isinstance(settings, str) or not settings.strip():
        raise ValueError("magmom_init must be a species mapping, numeric list, or nonempty rule string.")

    moments = [0.0] * len(atoms)
    rules = settings.strip().removesuffix(";").split(";")
    for number, rule in enumerate(rules, 1):
        context = f"magmom_init rule {number} ({rule.strip()!r})"
        if rule.count("=") != 1:
            raise ValueError(f"{context}: expected 'selector = moment'.")
        selector, value = (field.strip() for field in rule.split("="))
        if not selector:
            raise ValueError(f"{context}: selector cannot be empty.")
        try:
            moment = float(value)
        except ValueError as error:
            raise ValueError(f"{context}: moment must be a finite number.") from error
        if not math.isfinite(moment):
            raise ValueError(f"{context}: moment must be a finite number.")

        if selector == "default":
            indices = range(len(atoms))
        else:
            indices = _group_indices(atoms, selector, context)
        for index in indices:
            moments[index] = moment
    return moments
