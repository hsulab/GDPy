import copy

from gdpx.providers.ase.backend import DummyCalculator

from ..manager_base import BasePotentialManager
from ..optional import import_optional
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

        type_list = calc_params.pop("type_list", [])

        # Check if all models exist and update the self.calc_params
        # as the potential may be used in other directories if submitted by a scheduler.
        models = canonicalise_input_models(calc_params.pop("model", []))
        self.calc_params.update(model=models)

        estimate_uncertainty = calc_params.pop("estimate_uncertainty", False)

        calc = DummyCalculator()
        if self.calc_backend == "ase":
            if not models:
                self.calc = calc
                return
            NequIPCalculator = import_optional(
                "nequip.integrations.ase", package="nequip", purpose="use NequIP compiled-model inference"
            ).NequIPCalculator
            calc_params.setdefault("device", "cpu")
            if type_list:
                calc_params.setdefault("chemical_species_to_atom_type_map", {k: k for k in type_list})
            params_list = [dict(copy.deepcopy(calc_params), compile_path=m) for m in models]
            calc = build_a_committee_calculator(
                NequIPCalculator.from_compiled_model, params_list,
                estimate_uncertainty=estimate_uncertainty,
            )
        elif self.calc_backend == "lammps":
            from gdpx.providers.lammps.execution import Lammps

            command = calc_params.pop("command", "lmp")

            if models:
                pair_style = "nequip"
                pair_coeff = f"* * {str(models[0])}" + " {type_list}"
                calc = Lammps(
                    command=command,
                    pair_style=pair_style,
                    pair_coeff=pair_coeff,
                    **calc_params,
                )
                # Update several extra parameters
                calc.set(units="metal", atom_style="atomic")
                calc.set(newton="off")
        else:
            ...

        self.calc = calc
        return
