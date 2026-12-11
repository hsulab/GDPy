"""Public search-unit configuration and operator grouping overrides."""

import copy
from collections.abc import Mapping

from gdpx.structures.geometry.fragments import FragmentPolicy


def _mapping(value, path, allowed):
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {path} settings: " + ", ".join(sorted(unknown)))
    return value


def _kind(value, path):
    if not isinstance(value, str) or value not in {"atom", "molecule"}:
        raise ValueError(f"{path} must be 'atom' or 'molecule'.")
    return value


def normalise_search_units(settings):
    settings = _mapping(settings, "system.search_units", {"kind", "connectivity"})
    kind = _kind(settings.get("kind", "molecule"), "system.search_units.kind")
    connectivity = _mapping(settings.get("connectivity", {}),
                            "system.search_units.connectivity", {"rebuild", "bonds", "bond_scale", "bond_overrides"})
    rebuild = connectivity.get("rebuild", False)
    if not isinstance(rebuild, bool):
        raise ValueError("system.search_units.connectivity.rebuild must be a boolean.")
    bonds = _mapping(connectivity.get("bonds", {}),
                     "system.search_units.connectivity.bonds", {"scale", "overrides"})
    if "bonds" in connectivity and {"bond_scale", "bond_overrides"} & connectivity.keys():
        raise ValueError("Do not combine bonds with bond_scale or bond_overrides.")
    policy = FragmentPolicy(bond_ratio=connectivity.get("bond_scale", bonds.get("scale", 1.2)),
                            bond_cutoffs=connectivity.get("bond_overrides", bonds.get("overrides", {})))
    return dict(kind=kind, connectivity=dict(rebuild=rebuild,
        bond_scale=policy.bond_ratio, bond_overrides=policy.as_dict()["bond_cutoffs"]))


def pop_operator_search_unit(params, default):
    """Resolve and remove public grouping keys before constructing an operator."""
    if 'particle_kind' in params:
        if 'search_unit_kind' in params:
            raise ValueError('Use particle_kind or legacy search_unit_kind, not both.')
        params['search_unit_kind'] = params.pop('particle_kind')
    has_legacy = "use_fragments" in params
    legacy = params.pop("use_fragments", default)
    if not isinstance(legacy, bool):
        raise ValueError("Operator use_fragments must be a boolean.")
    if "search_unit_kind" not in params:
        return legacy
    value = _kind(params.pop("search_unit_kind"), "Operator search_unit_kind")
    if has_legacy and legacy != (value == "molecule"):
        raise ValueError("Operator search_unit_kind conflicts with use_fragments.")
    return value == "molecule"


def serialise_operator_search_units(value, modern=False):
    """Canonicalize grouping overrides in either BH lists or GA operator groups."""
    if isinstance(value, list):
        return [serialise_operator_search_units(item, modern) for item in value]
    if not isinstance(value, Mapping):
        return copy.deepcopy(value)
    result = {key: serialise_operator_search_units(item, modern) for key, item in value.items()}
    if "method" in result and ("use_fragments" in result or "search_unit_kind" in result or "particle_kind" in result):
        use_fragments = pop_operator_search_unit(result, True)
        result["particle_kind" if modern else "search_unit_kind"] = "molecule" if use_fragments else "atom"
    return result
