"""Shared interface selection and Symmetrix ASE construction."""

from .optional import import_optional
from .potential_utils import build_a_committee_calculator


def pop_interface(params, *, choices=("default", "symmetrix")):
    if "lammps_interface" in params:
        raise ValueError(
            "lammps_interface has been removed; use interface: default or interface: symmetrix."
        )
    interface = params.pop("interface", "default")
    if interface not in choices:
        raise ValueError(f"Unknown interface {interface!r}; choose from {choices}.")
    return interface


def validate_symmetrix(models, precision):
    if precision not in ("float32", "float64"):
        raise ValueError("Symmetrix precision must be float32 or float64.")
    if any(not model.endswith(".json") for model in models):
        raise ValueError(
            "Symmetrix requires an exported JSON model; use symmetrix_extract_mace "
            "or symmetrix_extract_nequip on the original checkpoint."
        )


def build_symmetrix(models, precision, params, estimate_uncertainty):
    calculator = import_optional(
        "symmetrix", package="symmetrix", purpose="use Symmetrix ASE inference"
    ).Symmetrix
    use_kokkos = params.pop("use_kokkos", True)
    if not isinstance(use_kokkos, bool):
        raise ValueError("Symmetrix use_kokkos must be a boolean.")
    if params:
        raise ValueError(f"Unsupported Symmetrix ASE parameters: {', '.join(sorted(params))}")
    return build_a_committee_calculator(
        calculator,
        [dict(model_file=model, dtype=precision, use_kokkos=use_kokkos) for model in models],
        estimate_uncertainty=estimate_uncertainty,
    )
