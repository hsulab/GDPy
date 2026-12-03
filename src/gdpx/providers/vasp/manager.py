import os
import pathlib

from gdpx.providers.ase.backend import DummyCalculator

from gdpx.providers.manager_base import BasePotentialManager


def set_environs(pp_path: str, vdw_path: str) -> None:
    """Set files need for calculation.

    Note:
        pp_path and vdw_path may not exist since we would like to create a
        dummy calculator.

    """
    # Pseudo potential path
    if "VASP_PP_PATH" in os.environ.keys():
        os.environ.pop("VASP_PP_PATH", "")
    os.environ["VASP_PP_PATH"] = pp_path

    # Vdw kernel path
    vdw_envname = "ASE_VASP_VDW"
    if vdw_envname in os.environ.keys():
        _ = os.environ.pop(vdw_envname, "")
    os.environ[vdw_envname] = vdw_path

    return


class VaspManager(BasePotentialManager):
    name = "vasp"

    implemented_backends = (
        "vasp",
        "interactive",
    )
    valid_combinations = (
        ("vasp", "vasp"),
        ("interactive", "ase"),
    )

    def _set_environs(self, pp_path, vdw_path) -> None:
        """Set files need for calculation.

        Note:
            pp_path and vdw_path may not exist since we would like to create a
            dummy calculator.

        """
        # Pseudo potential path
        if "VASP_PP_PATH" in os.environ.keys():
            os.environ.pop("VASP_PP_PATH", "")
        os.environ["VASP_PP_PATH"] = pp_path

        # Vdw kernel path
        vdw_envname = "ASE_VASP_VDW"
        if vdw_envname in os.environ.keys():
            _ = os.environ.pop(vdw_envname, "")
        os.environ[vdw_envname] = vdw_path

        return

    def register_calculator(self, calc_params: dict) -> None:
        """"""
        super().register_calculator(calc_params)

        # check whether the calculation will be sent to remote
        # If so, incar will be not read until actually simulation is performed.
        # The stored potter parameters should not contain remote.
        # Maybe it is better to move incar-related thing to VaspDriver...
        self.calc_params.pop("remote", None)
        is_remote = calc_params.pop("remote", False)

        # Some extra parameters
        command = calc_params.pop("command", None)
        directory = calc_params.pop("directory", pathlib.Path.cwd())

        use_socket = calc_params.pop("use_socket", False)

        # Some system-specific settings
        magmom_init = calc_params.pop("magmom_init", None)

        dft_plus_u = calc_params.pop("dft_plus_u", None)

        # Check whether check pp and vdw existence
        # since sometimes we'd like a dummy calculator

        inp_fdict = dict(
            incar=calc_params.pop("incar", None),
            pp_path=calc_params.pop("pp_path", ""),
            vdw_path=calc_params.pop("vdw_path", ""),
        )

        if not is_remote:
            for fname in inp_fdict.keys():
                inp_fdict[fname] = str(pathlib.Path(inp_fdict[fname]).resolve())
            self.calc_params.update(**inp_fdict)
        else:
            for fname, fpath in inp_fdict.items():
                if not pathlib.Path(fpath).is_absolute():
                    raise RuntimeError(f"{fname} for remote must be an absolute path.")

        calc = DummyCalculator()
        if self.calc_backend == "vasp":
            from ase.calculators.vasp import Vasp

            calc = Vasp(directory=directory, command=command)

            # Read before applying defaults: ASE may only fill unset values.
            if self._can_read_incar(inp_fdict["incar"], is_remote):
                calc.read_incar(inp_fdict["incar"])
            self._set_input_defaults(calc)
            self._set_environs(inp_fdict["pp_path"], inp_fdict["vdw_path"])

            # Update residual params
            calc.set(**calc_params)
        elif self.calc_backend == "interactive":
            from vasp_interactive import VaspInteractive

            # Command must contain the machine prefix, otherwise,
            # the vasp process will fail.
            calc = VaspInteractive(directory=directory, command=command, use_socket=use_socket)

            # Read before applying defaults: ASE may only fill unset values.
            if self._can_read_incar(inp_fdict["incar"], is_remote):
                calc.read_incar(inp_fdict["incar"])
            self._set_input_defaults(calc)

            # Set some vasp_interactive parameters
            calc.set(potim=0.0)
            calc.set(ibrion=-1)
            calc.set(ediffg=0)
            # calc.set(isif=3) # Does not support stress for now...

            self._set_environs(inp_fdict["pp_path"], inp_fdict["vdw_path"])

            # Update residual params
            calc.set(**calc_params)

        # Preserve species-based settings consumed by the VASP driver.
        calc.magmom_settings = magmom_init
        calc.dft_plus_u = dft_plus_u
        self.calc = calc

        return

    @staticmethod
    def _set_input_defaults(calc) -> None:
        """Fill missing inputs without replacing the INCAR functional."""
        if calc.string_params["gga"] is None:
            calc.set(gga="PE")
        if calc.input_params["pp"] is None:
            calc.set(pp="PBE")
        if calc.int_params["lorbit"] is None:
            calc.set(lorbit=10)
        calc.set(gamma=True)

    @staticmethod
    def _can_read_incar(incar, is_remote: bool) -> bool:
        """Read a deferred remote INCAR once it exists on the execution host."""
        if incar is None:
            return False
        return not is_remote or pathlib.Path(incar).is_file()
