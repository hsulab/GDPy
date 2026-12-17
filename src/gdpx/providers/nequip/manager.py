import copy

from gdpx.providers.ase.backend import DummyCalculator

from ..manager_base import BasePotentialManager
from ..optional import import_optional
from ..symmetrix_interface import pop_interface, validate_symmetrix, build_symmetrix
from ..potential_utils import build_a_committee_calculator, canonicalise_input_models


class NequipManager(BasePotentialManager):

    name = "nequip"
    implemented_backends = ("ase", "lammps")

    valid_combinations = (
        ("ase", "ase"),
        ("lammps", "ase"),
        ("lammps", "lammps"),
    )

    def register_calculator(self, calc_params, *args, **kwargs):
        """Register the calculator."""
        calc_params = copy.deepcopy(calc_params)
        if "flavour" in calc_params:
            raise ValueError(
                "NequIP no longer accepts parameters.flavour. For Allegro use "
                "potential.provider: allegro with backend: lammps; otherwise remove flavour."
            )
        super().register_calculator(calc_params, *args, **kwargs)

        interface = pop_interface(calc_params, choices=("default", "legacy", "symmetrix"))
        if interface == "symmetrix" and self.calc_backend not in ("ase", "lammps"):
            raise ValueError("Symmetrix supports only ASE and LAMMPS backends.")

        type_list = calc_params.pop("type_list", [])

        # Check if all models exist and update the self.calc_params
        # as the potential may be used in other directories if submitted by a scheduler.
        models = canonicalise_input_models(calc_params.pop("model", []))
        self.calc_params.update(model=models)

        precision = calc_params.pop("precision", "float32")

        estimate_uncertainty = calc_params.pop("estimate_uncertainty", False)

        if interface == "symmetrix":
            validate_symmetrix(models, precision)

        calc = DummyCalculator()
        if self.calc_backend == "ase":
            if not models:
                self.calc = calc
                return
            if interface == "symmetrix":
                self.calc = build_symmetrix(models, precision, calc_params, estimate_uncertainty)
                return
            if interface == "legacy":
                NequIPCalculator = import_optional(
                    "nequip.ase", package="nequip<0.7",
                    purpose="use legacy NequIP deployed-model inference",
                ).NequIPCalculator
                if "device" not in calc_params:
                    torch = import_optional("torch", package="torch", purpose="use legacy NequIP inference")
                    calc_params["device"] = "cuda" if torch.cuda.is_available() else "cpu"
                if type_list:
                    calc_params.setdefault("species_to_type_name", {k: k for k in type_list})
                loader = NequIPCalculator.from_deployed_model
                model_key = "model_path"
            else:
                NequIPCalculator = import_optional(
                    "nequip.integrations.ase", package="nequip",
                    purpose="use NequIP compiled-model inference",
                ).NequIPCalculator
                calc_params.setdefault("device", "cpu")
                if type_list:
                    calc_params.setdefault("chemical_species_to_atom_type_map", {k: k for k in type_list})
                loader = NequIPCalculator.from_compiled_model
                model_key = "compile_path"
            params_list = [dict(copy.deepcopy(calc_params), **{model_key: m}) for m in models]
            calc = build_a_committee_calculator(
                loader, params_list, estimate_uncertainty=estimate_uncertainty,
            )
        elif self.calc_backend == "lammps":
            from gdpx.providers.lammps.execution import Lammps

            command = calc_params.pop("command", "lmp")

            if models:
                if interface == "default" and not models[0].endswith((".nequip.pth", ".nequip.pt2")):
                    raise ValueError(
                        "Modern NequIP LAMMPS requires a .nequip.pth or .nequip.pt2 model "
                        "from nequip-compile (AOTInductor target: pair_nequip). "
                        "For nequip-deploy models, use interface: legacy and a legacy LAMMPS build."
                    )
                # Both plugin generations use the same pair style and Newton setting.
                # The command must select the matching modern or legacy LAMMPS build.
                pair_style = "nequip"
                if interface == "symmetrix":
                    if len(models) != 1:
                        raise ValueError("NequIP-Symmetrix LAMMPS only supports one model.")
                    pair_style = "symmetrix/nequip"
                    if precision == "float32":
                        pair_style += "/float32"
                pair_coeff = f"* * {str(models[0])}" + " {type_list}"
                calc = Lammps(
                    command=command,
                    pair_style=pair_style,
                    pair_coeff=pair_coeff,
                    **calc_params,
                )
                # Update several extra parameters
                calc.set(units="metal", atom_style="atomic")
                calc.set(newton="on" if interface == "symmetrix" else "off")
                if interface == "symmetrix":
                    calc.set(atom_modify="map yes")
        else:
            ...

        self.calc = calc
        return
