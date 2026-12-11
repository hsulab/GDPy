import abc
import copy
import dataclasses
import pathlib
import re
import shutil
import warnings
from typing import Optional, Union

import numpy as np
from ase import Atoms
from ase.calculators.calculator import compare_atoms
from ase.constraints import FixAtoms
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

from gdpx.core.component import BaseComponent
from gdpx.structures.groups import evaluate_constraint_expression
from gdpx.utils.archive import open_archive
from gdpx.utils.strconv import integers_to_string

from gdpx.execution.md import force_temperature
from gdpx.execution.executor import SingleStructureExecutor

# Key name for earlystopping in atoms.info.
EARLYSTOP_KEY: str = "earlystop"


def check_constraint_consistency(cons_expr: str, beg_atoms: Atoms, end_atoms: Atoms) -> bool:
    """"""
    is_consistent = True

    _, beg_frozen_indices = evaluate_constraint_expression(beg_atoms, cons_expr)
    if beg_frozen_indices:
        _, end_frozen_indices = evaluate_constraint_expression(end_atoms, cons_expr)
        if integers_to_string(end_frozen_indices, inp_convention="ase") != integers_to_string(
            beg_frozen_indices, inp_convention="ase"
        ):
            is_consistent = False
        end_atoms.set_constraint(constraint=None)
        end_atoms.set_constraint(FixAtoms(indices=beg_frozen_indices))

    return is_consistent


@dataclasses.dataclass
class Controller:
    #: Thermostat name.
    name: str = "controller"  # thermostat or barostat

    #: Parameter unit type (see ase.lammps).
    units: str = "metal"

    #: Parameters.
    params: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class DriverSetting:
    """These are geometric parameters. Electronic?"""

    #: Machine-related prefix added before executable (e.g. mpirun).
    machine_prefix: str = ""

    #: Simulation task.
    task: str = "min"

    #: Driver setting.
    backend: str = "external"

    #: Whether check convergence based on the trajectory.
    check_trajectory_convergence: bool = False

    #: Some observers
    observers: Optional[list[dict]] = None

    #: Random seed for velocity initialisation.
    velocity_seed: Optional[int] = None

    #: Whether ignore atoms' velocities and initialise it from the scratch.
    ignore_atoms_velocities: bool = False

    #: Whether remove rotation when init velocity.
    remove_rotation: bool = True

    #: Whether remove translation when init velocity.
    remove_translation: bool = True

    #: MD Timestep in [fs].
    timestep: float = 1.0

    #: MD temperature in [Kelvin].
    temp: float = 300.0

    #: MD temperature at the end in [Kelvin].
    tend: Optional[float] = None

    #: MD pressure in [bar].
    press: float = 1.0

    #: MD pressure at the end in [bar].
    pend: Optional[float] = None

    #: The interval steps to dump output files (e.g. trajectory).
    dump_period: int = 1

    #: The interval steps to save a check point used for restart.
    ckpt_period: int = 100

    #: The number of checkpoints to save.
    ckpt_number: int = 3

    #: Energy tolerance in minimisation, 1e-5 [eV].
    emax: Optional[float] = None

    #: Force tolerance in minimisation, 5e-2 eV/Ang.
    fmax: Optional[float] = None

    #: Stress tolerance in minimisation, 1e-1 GPa.
    smax: Optional[float] = None

    #: Number of steps for minimisation or molecular dynamics.
    steps: int = 0

    #: How to constrain/fix/freeze some atoms in a structure.
    constraint: Optional[str] = None

    #: Parameters that are used to update
    _internals: dict = dataclasses.field(default_factory=dict)

    def get_init_params(self):
        """"""

        return copy.deepcopy(self._internals)

    def get_run_params(self, *args, **kwargs):
        """"""
        _ = args, kwargs
        raise NotImplementedError(f"{self.__class__.__name__} has no function for run params.")


class BaseDriver(SingleStructureExecutor):
    #: Driver's name.
    name: str = "abstract"

    #: Atoms that is for state check.
    atoms: Optional[Atoms] = None

    #: Whether check the dynamics is converged, and re-run if not.
    ignore_convergence: bool = False

    #: Whether accepct the bad structure due to crashed FF or SCF-unconverged DFT.
    accept_bad_structure: bool = False

    #: List of output files would be removed when restart.
    removed_fnames: list[str] = []

    #: Parameters for PotentialManager.
    pot_params: Optional[dict] = None

    def __init__(
        self,
        calc,
        params: dict,
        directory="./",
        ignore_convergence: bool = False,
        random_seed: Optional[Union[int, dict]] = None,
        *args,
        **kwargs,
    ):
        """Init a driver.

        Args:
            calc: The ase calculator.
            params: Driver parameters.
            directory: Working directory.

        """
        super().__init__(directory=directory, random_seed=random_seed, *args, **kwargs)

        self.calc = calc
        self.calc.reset()

        self.cache_traj: Optional[list[Atoms]] = None

        self.ignore_convergence = ignore_convergence

        self._org_params = copy.deepcopy(params)
        self.canonicalise_parameters()

        if hasattr(self, "setting_cls"):
            self.setting = self.setting_cls(**params)  # type: ignore
        else:
            # We need init self.setting in subclass's init
            ...

        assert isinstance(self.setting, DriverSetting)

        return

    def canonicalise_parameters(self) -> None:
        """ "Canonicalise parameters especially for path-like inputs."""

        return

    @BaseComponent.directory.setter
    def directory(self, directory: Union[str, pathlib.Path]):
        """"""
        # NOTE: directory is set before self.calc is defined...
        #       ASE uses str path, so to avoid inconsistency here
        self._directory = pathlib.Path(directory).resolve()
        if hasattr(self, "calc"):
            self.calc.directory = str(self.directory)

        return

    def reset(self) -> None:
        """Remove results stored in dynamics calculator."""
        self.calc.reset()

        return

    def run(self, atoms, read_ckpt: bool = True, *args, **kwargs) -> None:
        """Return the last frame of the simulation.

        Copy input atoms, and return a new atoms. Check whether the simulation is
        finished and retrieve stored results.

        The simulation should either run from the scratch or restart from a given
        checkpoint...

        """
        # NOTE: input atoms from WORKER may have minimal properties as
        #       cell, pbc, positions, symbols, tags, momenta...
        atoms = atoms.copy()
        from .constraints import resolve_calculation_constraint
        expression = kwargs.get('constraint', getattr(self.setting, 'constraint', None))
        resolved = resolve_calculation_constraint(atoms, expression, self.directory, restart=read_ckpt)
        if resolved is not None:
            kwargs['constraint'] = resolved

        # set driver's atoms to the current one
        if isinstance(self.atoms, Atoms):
            warnings.warn("Driver has attached atoms object.", RuntimeWarning)
            system_changes = compare_atoms(atoms1=self.atoms, atoms2=atoms, tol=1e-15)
            self._debug(f"system_changes: {system_changes}")
            self._debug(f"atoms to compare: {self.atoms} {atoms}")
            if len(system_changes) > 0:
                system_changed = True
            else:
                system_changed = False
        else:
            system_changed = False

        # backup calculator
        prev_params = copy.deepcopy(self.calc.parameters)

        # run step
        if hasattr(self.calc, "command"):  # CommitteeCalculator has no command.
            prev_command = self.calc.command
            self.calc.command = self.setting.machine_prefix + " " + prev_command
        else:
            prev_command = ""

        def restore_calculator_state():
            if hasattr(self.calc, "command"):
                self.calc.command = prev_command
            self.calc.parameters = prev_params
            self.calc.reset()

        try:
            self._run_step(atoms, system_changed, read_ckpt, *args, **kwargs)
        except BaseException:
            try:
                restore_calculator_state()
            except Exception as cleanup_error:
                # Cleanup must not replace the computation's original traceback.
                self._debug(f"Failed to restore calculator state: {cleanup_error!r}")
            raise
        else:
            restore_calculator_state()

        return

    def _run_step(self, atoms, system_changed, read_ckpt, *args, **kwargs):
        """"""
        # run dynamics
        self.cache_traj: Optional[list[Atoms]] = None
        if not self._verify_checkpoint():
            # If there is no valid checkpoint, just run the simulation from the scratch
            self._debug(f"... start from the scratch @ {self.directory.name} ...")
            self.directory.mkdir(parents=True, exist_ok=True)
            self._irun(atoms, *args, **kwargs)
        else:
            # If there is any valid checkpoint...
            if not system_changed:
                self._debug(f"... system not changed @ {self.directory.name} ...")
                converged = self.read_convergence()
                self._debug(f"... convergence {converged} ...")
                if not converged:
                    self._debug(f"... continue from unconverged @ {self.directory.name} ...")
                    ckpt_wdir = self._save_checkpoint() if read_ckpt else None
                    self._debug(f"... checkpoint @ {str(ckpt_wdir)} ...")
                    self._irun(
                        atoms,
                        ckpt_wdir=ckpt_wdir,
                        cache_traj=self.cache_traj,
                        *args,
                        **kwargs,
                    )
                    self.cache_traj = None
                else:
                    self._debug(f"... converged @ {self.directory.name} ...")
            else:
                self._debug(f"... start after clean up @ {self.directory.name} ...")
                self._irun(atoms, *args, **kwargs)

        return

    def _verify_checkpoint(self, *args, **kwargs) -> bool:
        """Check whether there is a previous calculation in the `self.directory`."""
        _ = args, kwargs

        return self.directory.exists()

    def _save_checkpoint(self):
        """Save the previous simulation to a checkpoint directory."""
        # find previous runs...
        prev_wdirs = sorted(
            self.directory.glob(r"[0-9][0-9][0-9][0-9][.]run"),
            key=lambda p: int(p.name[:4]),
        )
        self._debug(f"prev_wdirs: {prev_wdirs}")

        # get output files
        has_outputs = False
        pattern = re.compile(r"[0-9]{4}[.]run")
        for p in self.directory.iterdir():
            if re.match(pattern, p.name) or p.name in {"_meta", "results", "gdp.out"}:
                continue
            else:
                has_outputs = True
                break

        # backup files
        if has_outputs:
            curr_index = len(prev_wdirs)
            curr_wdir = self.directory / f"{str(curr_index).zfill(4)}.run"
            self._debug(f"curr_wdir: {curr_wdir}")
            curr_wdir.mkdir()
            for x in self.directory.iterdir():
                if not re.match(r"[0-9]{4}\.run", x.name) and x.name not in {"_meta", "results", "gdp.out"}:
                    shutil.move(x, curr_wdir)  # save everything...
                else:
                    ...
        elif prev_wdirs:
            curr_wdir = prev_wdirs[-1].resolve()
            self._debug(f"No outputs in {str(self.directory)} and they may be backed up before.")
        else:
            curr_wdir = None

        return curr_wdir

    @abc.abstractmethod
    def _irun(self, atoms: Atoms, *args, **kwargs):
        """Prepare input structure (atoms) and parameters and run the simulation."""

        return

    def _preprocess_constraints(self, atoms: Atoms, run_params: dict) -> None:
        """Preserve input constraints unless an explicit expression overrides them.

        If have cons in kwargs overwrite current cons stored in atoms.

        """
        cons_expr = run_params.pop("constraint", None)
        if cons_expr is None:
            return
        atoms.set_constraint(constraint=None)
        _, frozen_indices = evaluate_constraint_expression(atoms, cons_expr)
        if frozen_indices:
            atoms.set_constraint(FixAtoms(indices=frozen_indices))
        else:
            ...

        return

    def _prepare_velocities(
        self,
        atoms: Atoms,
        velocity_seed: Optional[int],
        ignore_atoms_velocities: bool,
    ):
        """"""
        # - velocity
        # NOTE: every dynamics will have a new rng...
        if velocity_seed is None:
            self._print(f"MD Driver's velocity_seed: {self.random_seed}")
            vrng = np.random.Generator(np.random.PCG64(self.random_seed))
        else:
            self._print(f"MD Driver's velocity_seed: {velocity_seed}")
            # vrng = np.random.default_rng(velocity_seed)
            vrng = np.random.Generator(np.random.PCG64(velocity_seed))

        if not ignore_atoms_velocities and atoms.get_kinetic_energy() > 0.0:
            # use atoms attached momenta
            ...
        else:
            # nve does not have temp in dyn_params so we use setting.temp
            # for all ensembles just for consistency
            target_temperature = self.setting.temp
            MaxwellBoltzmannDistribution(atoms, temperature_K=target_temperature, rng=vrng)
            if self.setting.remove_rotation:
                ZeroRotation(atoms, preserve_temperature=False)
            if self.setting.remove_translation:
                Stationary(atoms, preserve_temperature=False)
            # NOTE: respect constraints
            #       ase code does not consider constraints
            force_temperature(atoms, target_temperature, unit="K")

        return

    def read_convergence_from_trajectory(self, frames: list[Atoms]) -> bool:
        """Check convergence based on the trajectory.

        Args:
            frames: List of Atoms objects.

        Returns:
            Whether the simulation is converged.

        """
        converged = False

        num_frames = len(frames)
        if num_frames == 0:
            return converged

        if self.setting.steps > 0:
            step = frames[-1].info["step"]
            self._debug(f"nframes: {num_frames}")
            if self.setting.task == "min" or self.setting.task == "cmin":
                # check geometric convergence (forces) with constraints that are loaded from settings
                # since some drivers does not store constraints in trajectories.
                cons_expr = self.setting.get_run_params().get("constraint", None)
                from .constraints import saved_calculation_constraint
                cons_expr = saved_calculation_constraint(self.directory, cons_expr)
                if cons_expr is not None:
                    is_constraint_consistent = check_constraint_consistency(cons_expr, frames[0], frames[-1])
                    if not is_constraint_consistent:
                        self._print(f"Constraint changes after calculation due to {cons_expr}. Most times it is fine.")
                # Match ASE/VASP: use the largest per-atom force norm after constraints.
                # TODO: Check criterion more than fmax, such as structure displacement in cp2k.
                forces = frames[-1].get_forces(apply_constraint=True)
                maxfrc = np.linalg.norm(forces, axis=1).max()
                if maxfrc <= self.setting.fmax or step + 1 >= self.setting.steps:
                    converged = True
                self._debug(
                    f"min convergence: {converged} step: {step + 1} >=? {self.setting.steps} maxfrc: {maxfrc} <=? {self.setting.fmax}"
                )
            elif self.setting.task == "md":
                if step + 1 >= self.setting.steps:  # step startswith 0
                    converged = True
                self._debug(f"md convergence: {converged} step: {step + 1} >=? {self.setting.steps}")
            else:
                raise NotImplementedError("Unknown task in read_convergence.")
            # check if simulation stops early
            earlystop = frames[-1].info.get(EARLYSTOP_KEY, False)
            if earlystop:
                converged = True
                self._debug("  the simulation early stopped.")
        else:
            # just spc, only need to check force convergence
            if num_frames == 1:
                converged = True
            self._debug(f"spc convergence: {converged} num_frames: {num_frames} ==? 1")

        return converged

    def read_convergence(self) -> bool:
        """Read output to check whether the simulation is converged.

        TODO:
            If not converged, specific params in input files should be updated.

        """
        if self.ignore_convergence:
            return True

        # For some large simulations, the convergence check by reading the trajectory
        # can be very time-consuming. Thus, we implement another way to check convergence
        # by reading some lines in the logfile for some driver backends.
        if not self.setting.check_trajectory_convergence and hasattr(self, "read_convergence_from_logfile"):
            converged = self.read_convergence_from_logfile()
        else:
            # check whether the driver is coverged
            if self.cache_traj is None:
                traj_frames = self.read_trajectory()  # NOTE: DEAL WITH EMPTY FILE ERROR
            else:
                traj_frames = self.cache_traj

            # check if this structure is bad
            is_badstru = False
            for a in traj_frames:
                curr_is_badstru = a.info.get("is_badstru", False)
                if curr_is_badstru:
                    is_badstru = True
                    break
            else:
                ...

            if self.accept_bad_structure:
                return True
            else:
                if is_badstru:
                    return False
                else:
                    ...

            # check actual convergence
            converged = self.read_convergence_from_trajectory(traj_frames)

        return converged

    @abc.abstractmethod
    def read_trajectory(self, *args, **kwargs) -> list[Atoms]:
        """Read trajectory in the current working directory."""

        ...

    def _read_a_single_trajectory(self, *args, **kwargs) -> list[Atoms]:
        """"""
        _ = args, kwargs

        raise NotImplementedError()

    def _aggregate_trajectories(self, check_energy: bool = False, archive_path=None, *args, **kwargs) -> list[Atoms]:
        """"""
        prev_wdirs = []
        if archive_path is None:
            prev_wdirs = sorted(self.directory.glob(r"[0-9][0-9][0-9][0-9][.]run"))
        else:
            pattern = self.directory.name + "/" + r"[0-9][0-9][0-9][0-9][.]run"
            with open_archive(archive_path) as tar:
                for tarinfo in tar:
                    if tarinfo.isdir() and re.match(pattern, tarinfo.name):
                        prev_wdirs.append(tarinfo.name)
            prev_wdirs = [self.directory / pathlib.Path(p).name for p in sorted(prev_wdirs)]
        self._debug(f"prev_wdirs@{self.directory.name}: {prev_wdirs}")

        all_wdirs = prev_wdirs + [self.directory]

        traj_list = []
        for w in all_wdirs:
            curr_frames = self._read_a_single_trajectory(w, archive_path=archive_path, **kwargs)
            if curr_frames:
                traj_list.append(curr_frames)

        # -- concatenate
        # NOTE: For DFT calculations,
        #       some spin systems may give different scf convergence on the same
        #       structure. Sometimes, the preivous failed but the next run converged,
        #       The concat below uses the latest one...
        # FIXME: Check if energies are consistent? DFT spin energy inconsistent see above?
        traj_frames, num_trajs = [], len(traj_list)
        if num_trajs == 1:
            traj_frames.extend(traj_list[0])
        elif num_trajs > 1:
            for i in range(1, num_trajs):
                curr_beg_frame = traj_list[i][0]
                curr_beg_step = curr_beg_frame.info["step"]
                prev_steps = [a.info["step"] for a in traj_list[i - 1]]
                prev_traj = traj_list[i - 1][: prev_steps.index(curr_beg_step) + 1]
                prev_end_frame = prev_traj[-1]
                assert np.allclose(prev_end_frame.positions, curr_beg_frame.positions), (
                    f"{self.directory.name} Traj {i - 1} and traj {i} are not consecutive in positions."
                )
                if check_energy:
                    assert np.allclose(
                        prev_end_frame.get_potential_energy(),
                        curr_beg_frame.get_potential_energy(),
                    ), f"{self.directory.name} Traj {i - 1} and traj {i} are not consecutive in energy."
                traj_frames.extend(prev_traj[:-1])
            traj_frames.extend(traj_list[-1])
        else:
            ...

        # We only keep structures at dump_period and the last one.
        # If ckpt_period != dump_period, sometimes the structure at ckpt_period is
        # only save but we do not need it so remove it here!
        frames = []
        for a in traj_frames:
            if a.info["step"] % self.setting.dump_period == 0:
                frames.append(a)
        if traj_frames and traj_frames[-1].info["step"] % self.setting.dump_period != 0:
            frames.append(traj_frames[-1])

        from .constraints import restore_calculation_constraints
        restore_calculation_constraints(frames, self.directory, archive_path=archive_path)
        return frames

    def as_dict(self) -> dict:
        """Return parameters of this driver."""
        params = dict(
            backend=self.name,
            ignore_convergence=self.ignore_convergence,
            random_seed=self.random_seed,
        )
        # NOTE: we use original params otherwise internal param names would be
        #       written out and make things confusing
        #       org_params are merged params that have init and run sections
        org_params = copy.deepcopy(self._org_params)

        # - update some special parameters
        constraint = self.setting.constraint
        org_params["constraint"] = constraint

        params.update(org_params)

        return params
