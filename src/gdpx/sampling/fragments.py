"""Sampling integration for geometry-owned fragment identities."""

from gdpx.structures.geometry.fragments import (
    FragmentPolicy, component, element_pair, positive_number,
)


BOND_OPERATORS = frozenset({"bond_break", "bond_form"})


def normalise_fragment_detection(settings=None):
    from collections.abc import Mapping
    if settings is None:
        settings = {}
    if not isinstance(settings, Mapping):
        raise ValueError("system.fragment_detection must be a mapping.")
    unknown = settings.keys() - {"enabled", "bond_ratio", "bond_cutoffs"}
    if unknown:
        raise ValueError("Unknown fragment_detection settings: " + ", ".join(sorted(unknown)))
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("system.fragment_detection.enabled must be a boolean.")
    policy = FragmentPolicy(**{k: v for k, v in settings.items() if k != "enabled"})
    return dict(enabled=enabled, **policy.as_dict())


def fragment_policy_for(operators, fragment_detection=None):
    detection = normalise_fragment_detection(fragment_detection)
    policies = [op.fragment_policy for op in operators if op.name in BOND_OPERATORS]
    if not policies and not detection["enabled"]:
        return None
    if any(op.name not in BOND_OPERATORS | {"rotate", "move", "rattle", "bounce"} for op in operators):
        raise ValueError("Fragment reconciliation requires atom-order-preserving geometry operators.")
    if any(policy.as_dict() != policies[0].as_dict() for policy in policies[1:]):
        raise ValueError("All bond operators in a search must use the same fragment policy.")
    if detection["enabled"]:
        return FragmentPolicy(**{k: v for k, v in detection.items() if k != "enabled"})
    return policies[0]
