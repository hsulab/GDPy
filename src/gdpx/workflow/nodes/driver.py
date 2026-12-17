import copy
import itertools
import pathlib
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Optional, Union

import h5py
import numpy as np
from ase import Atoms
from ase.io import read, write
from joblib import Parallel, delayed

from gdpx import config
from gdpx.providers.ase.observer import create_an_observer
from gdpx.workflow.session.registry import workflow_registers as registers
from gdpx.data.array import AtomsNDArray
from gdpx.execution import Runtime, resolve_runtime
from gdpx.providers.specs import thaw
from gdpx.execution.factory import create_worker, create_worker_chains, create_workers
from gdpx.workflow.nodes.runtime import RuntimeVariable
from gdpx.analysis.selectors.scf import ScfSelector
from gdpx.workflow.session.operation import Operation
from gdpx.workflow.session.variable import Variable
from gdpx.utils.profiler import CustomTimer
from gdpx.execution.workers.drive import DriverBasedWorker
from gdpx.execution.workers.metadata import WorkerMetadata


def _logical_trajectories(worker, trajectories):
    """Restore the variant axis independently of physical batch workers."""
    runtimes = getattr(worker, "runtimes", ())
    if worker.runtime.config.dispatch.pairing == "zip" or len(runtimes) <= 1:
        return [trajectories]
    count = len(runtimes)
    if len(trajectories) % count:
        raise ValueError("Grouped trajectories do not contain every runtime variant.")
    return [trajectories[index::count] for index in range(count)]


def _logical_runtime_count(workers):
    return sum(1 if worker.runtime.config.dispatch.pairing == "zip" else
               (len(getattr(worker, "runtimes", ())) or 1) for worker in workers)


def extract_results_from_workers(
    directory: pathlib.Path,
    workers: list[DriverBasedWorker],
    *,
    safe_inspect: bool = True,
    use_archive: bool = True,
    print_func=print,
    debug_func=print,
) -> tuple[str, AtomsNDArray]:
    """"""
    _print = print_func
    _debug = debug_func

    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)

    nworkers = len(workers)
    worker_status = [False] * nworkers

    _debug(f"workers: {workers}")

    trajectories = []
    for i, worker in enumerate(workers):
        # TODO: How to save trajectories into one file?
        #       probably use override function for read/write
        #       i - worker, j - cand
        _print(f"worker: {str(worker.directory)}")
        cached_trajs_dpath = directory / f"{worker.directory.parent.name}-w{i}"
        if not cached_trajs_dpath.exists():
            if safe_inspect:
                # inspect again for using extract without drive
                worker.inspect(resubmit=False)
                if not (worker.get_number_of_running_jobs() == 0):
                    _print(f"{worker.directory} is not finished.")
                    break
            else:
                # If compute enables extract, it has already done the inspects
                # thus we can skip them here.
                ...
            cached_trajs_dpath.mkdir(parents=True, exist_ok=True)
            curr_trajectories = worker.retrieve(include_retrieved=True, use_archive=use_archive)
            AtomsNDArray(curr_trajectories).save_file(cached_trajs_dpath / "dataset.h5")
        else:
            curr_trajectories = AtomsNDArray.from_file(cached_trajs_dpath / "dataset.h5").tolist()

        trajectories.extend(_logical_trajectories(worker, curr_trajectories))

        worker_status[i] = True

    trajectories = AtomsNDArray(trajectories)

    status = "unfinished"
    if all(worker_status):
        status = "finished"
    else:
        ...

    return status, trajectories


def extract_results_from_workers_compact(
    directory: pathlib.Path,
    workers: list[DriverBasedWorker],
    *,
    safe_inspect: bool = True,
    use_archive: bool = True,
    print_func=print,
    debug_func=print,
) -> tuple[str, AtomsNDArray]:
    """"""
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)

    nworkers = len(workers)
    worker_status = [False] * nworkers

    debug_func(f"workers: {workers}")

    cache_fpath = directory / "cache.h5"
    if not cache_fpath.exists():
        with h5py.File(cache_fpath, "w") as fopen:
            ...
    with h5py.File(cache_fpath, "r+") as fopen:
        trajectories = []
        for i, worker in enumerate(workers):
            print_func(f"worker: {str(worker.directory)}")
            grp_name = f"{worker.directory.parent.name}-{i:>04d}"
            if grp_name not in fopen:
                if safe_inspect:
                    # inspect again for using extract without drive
                    worker.inspect(resubmit=False)
                    if not (worker.get_number_of_running_jobs() == 0):
                        print_func(f"{worker.directory} is not finished.")
                        break
                else:
                    # If compute enables extract, it has already done the inspects
                    # thus we can skip them here.
                    ...
                curr_trajectories = worker.retrieve(include_retrieved=True, use_archive=use_archive)
                AtomsNDArray(curr_trajectories).save_file(fopen, grp_name=grp_name)
            else:
                curr_trajectories = AtomsNDArray.from_file(fopen, grp_name=grp_name).tolist()

            trajectories.extend(_logical_trajectories(worker, curr_trajectories))

            worker_status[i] = True

        trajectories = AtomsNDArray(trajectories)

    status = "unfinished"
    if all(worker_status):
        status = "finished"
    else:
        ...

    return status, trajectories


def get_shape_data(shape_dir: pathlib.Path):
    # Load previous structures' shape
    if shape_dir.exists():
        inp_shape = np.loadtxt(shape_dir / "shape.dat", dtype=int)
        inp_markers = np.loadtxt(shape_dir / "markers.dat", dtype=int)
    else:
        inp_shape = None
        inp_markers = None

    return inp_shape, inp_markers


def get_input_layout(directory: pathlib.Path):
    """Read frozen output layout, falling back to pre-manifest shape files."""
    metadata = WorkerMetadata(directory)
    if metadata.inputs.path.exists():
        record = metadata.inputs.read()["workers"].get(metadata.worker, {})
        layout = record.get("layout")
        if layout is not None:
            return layout["shape"], layout["selected_indices"], layout
    shape, markers = get_shape_data(directory / "_shape")
    return shape, markers, None


def _is_single_point_driver(driver) -> bool:
    """Return whether a driver produces one result for each input structure."""
    task = getattr(driver.setting, "task", None)
    if task == "spc":
        return True

    # Backward compatibility: single-point calculations used to be represented
    # as zero-step minimisations.
    return task == "min" and getattr(driver.setting, "steps", 0) <= 0


def convert_results_to_structures(
    structures: AtomsNDArray,
    inp_shape,
    inp_markers,
    *,
    reduce_single_worker: bool = True,
    merge_workers: bool = False,
    workers=None,
    input_layout=None,
    print_func=print,
    debug_func=print,
):
    """Convert `compute` resulst into structures with a proper shape."""
    # TODO: Convert to correct input data shape for spc workers...
    #       Optimise the codes here?
    print_func(f"target structure shape: {inp_shape}")
    print_func(f"input  structure shape: {structures.shape}")
    if inp_shape is not None and inp_markers is not None:
        input_markers = [
            tuple(int(x) for x in marker)
            for marker in np.atleast_2d(inp_markers)
        ]
        converted_structures = []
        for curr_structures in structures:  # shape (nworkers, ncandidates, 1)
            curr_structures = list(itertools.chain(*curr_structures))
            inp_shape_ = tuple(int(x) for x in np.atleast_1d(inp_shape))
            if len(curr_structures) != len(input_markers):
                raise ValueError(
                    "Number of computed structures does not match input markers: "
                    f"{len(curr_structures)} != {len(input_markers)}."
                )
            marker_map = {
                tuple(int(x) for x in marker): result
                for marker, result in zip(input_markers, curr_structures)
            }
            print_func(f"previous  structure shape: {inp_shape}")
            print_func(f"target    structure shape: {inp_shape_}")
            # Get a full list of indices and fill None to a flatten Atoms list
            full_list = list(itertools.product(*[range(x) for x in inp_shape_]))
            curr_converted_structures = [marker_map.get(iloc) for iloc in full_list]
            # Reshape
            for s in inp_shape_[:0:-1]:
                npoints = len(curr_converted_structures)
                repeats = int(npoints / s)
                reshaped_converted_structures = [
                    [curr_converted_structures[i] for i in range(r * s, (r + 1) * s)] for r in range(repeats)
                ]
                curr_converted_structures = reshaped_converted_structures
            converted_structures.append(curr_converted_structures)
        converted_structures = AtomsNDArray(converted_structures)
    else:  # No data available to convert structures
        converted_structures = structures

    # Further convert
    if reduce_single_worker and converted_structures.shape[0] == 1:
        converted_structures = converted_structures[0]

    if merge_workers:  # squeeze the dimension one...
        converted_structures = list(itertools.chain(*converted_structures))
    converted_structures = AtomsNDArray(converted_structures)
    if workers is not None and inp_shape is None and not merge_workers:
        from gdpx.providers.configuration import resolve_executor_parameters

        runtimes = [runtime for worker in workers
                    for runtime in (getattr(worker, "runtimes", ()) or (worker.runtime,))]
        if converted_structures.ndim == 3:
            temperatures = [resolve_executor_parameters(
                runtime.config.executor.parameters, runtime.config.executor.method
            ).get("temp") for runtime in runtimes]
            temperature_axis = (all(value is not None for value in temperatures)
                                and len(set(temperatures)) == len(temperatures))
            name = "temperature" if temperature_axis else "variant"
            converted_structures = AtomsNDArray(
                converted_structures, dims=(name, "structure", "frame"),
                coords={name: temperatures if temperature_axis else list(range(len(runtimes)))},
            )
        elif converted_structures.ndim == 2:
            converted_structures = AtomsNDArray(converted_structures, dims=("structure", "frame"))
    if input_layout is not None and not merge_workers:
        dims = tuple(input_layout["dims"])
        coords = input_layout.get("coords", {})
        if converted_structures.ndim == len(dims) + 1:
            dims = ("worker",) + dims
        if converted_structures.ndim == len(dims):
            converted_structures = AtomsNDArray(converted_structures, dims=dims, coords=coords)
    print_func(f"extracted_results: {converted_structures}")

    return converted_structures


@registers.operation.register
class compute(Operation):
    """Drive structures."""

    def __init__(
        self,
        runtime: Variable,
        *,
        structures: Optional[Variable] = None,
        builder: Optional[Variable] = None,
        batchsize: Optional[int] = None,
        share_wdir: bool = False,
        retain_info: bool = False,
        extract_data: bool = True,
        use_archive: bool = True,
        merge_workers: bool = False,
        reduce_single_worker: bool = True,
        check_scf_convergence: bool = False,
        estimate_uncertainty: Optional[bool] = None,
        ignore_previous_selections: bool = False,
        directory: Union[str, pathlib.Path] = "./",
    ):
        """Initialise a compute operation.

        Args:
            builder: A builder node.
            runtime: A resolved runtime node or explicit runtime list.
            batchsize: Worker's batchsize can be overwritten by this.
            share_wdir: Worker's share_wdir can be overwritten by this.
            retain_info: Worker's retain_info parameter.
            estimate_uncertainty: Override the runtime potential for this step only;
                None preserves its configured uncertainty setting.
            directory: Operation's directory that stores results can be set by Session.

        """
        if estimate_uncertainty is not None and not isinstance(estimate_uncertainty, bool):
            raise TypeError("estimate_uncertainty must be a boolean or None.")
        self.estimate_uncertainty = estimate_uncertainty

        # We need deprecate builder in the newer versions.
        if structures is None:
            if builder is not None:
                structures = builder
            else:
                raise RuntimeError("Either `structures` or `builder` should be set.")
        else:
            ...
        super().__init__(input_nodes=[structures, runtime], directory=directory)

        # - worker-run-related settings
        self.batchsize = batchsize
        self.share_wdir = share_wdir
        self.retain_info = retain_info

        # - worker-retrieve-related settings
        self.extract_data = extract_data
        self.use_archive = use_archive
        self.merge_workers = merge_workers
        self.reduce_single_worker = reduce_single_worker

        # -
        self.check_scf_convergence = check_scf_convergence

        self.ignore_previous_selections = ignore_previous_selections

        return

    def _preprocess_input_nodes(self, input_nodes):
        """"""
        structures, runtime = input_nodes
        if isinstance(runtime, Mapping):
            runtime = RuntimeVariable.from_mapping(runtime, directory=self.directory)
        return structures, runtime

    def forward(
        self,
        structures: Union[list[Atoms], AtomsNDArray],
        runtimes,
    ) -> Union[list[DriverBasedWorker], list[AtomsNDArray]]:
        """Run simulations with given structures and workers.

        Workers' working directory and batchsize are probably set.
        Sometimes we need workers as some operations can be applied while
        other times we need directly the trajectories to save operation definitions
        in our session configuration files.

        Returns:
            Workers with correct directory and batchsize or AtomsNDArray.

        """
        super().forward()

        if self.estimate_uncertainty is not None:
            def override(runtime):
                if not isinstance(runtime, Runtime):
                    raise TypeError("compute requires Runtime values.")
                parameters = thaw(runtime.config.potential.parameters)
                parameters["estimate_uncertainty"] = self.estimate_uncertainty
                potential = replace(runtime.config.potential, parameters=parameters)
                return resolve_runtime(replace(runtime.config, potential=potential))

            if isinstance(runtimes, Runtime):
                runtimes = override(runtimes)
            elif isinstance(runtimes, (list, tuple)):
                runtimes = tuple(override(runtime) for runtime in runtimes)

        if isinstance(runtimes, Runtime):
            workers = [create_worker(runtimes)]
        elif isinstance(runtimes, (list, tuple)) and all(isinstance(item, Runtime) for item in runtimes):
            workers = create_workers(runtimes)
        else:
            raise TypeError(f"compute requires Runtime values, got {type(runtimes).__name__}.")

        num_workers = len(workers)

        input_layout = None

        # FIXME: It is better to move this part to driver...
        #       We only convert spc worker structures shape here...
        if num_workers == 1 and _is_single_point_driver(workers[0].driver):
            # check input data type
            inp_shape, inp_markers = None, None
            if isinstance(structures, AtomsNDArray):
                if not self.ignore_previous_selections:
                    curr_markers = structures.markers
                else:
                    curr_markers = structures.init_markers
                frames = structures.get_marked_structures(markers=curr_markers)
                num_frames = len(frames)
                inp_shape = structures.shape
                inp_markers = [tuple(iloc) for iloc in np.argwhere(curr_markers)]
            else:  # assume it is just a list of Atoms
                frames = structures
                num_frames = len(frames)
                inp_shape = (1, num_frames)
                inp_markers = [(0, i) for i in range(num_frames)]
            input_layout = dict(
                version=1,
                shape=list(inp_shape),
                selected_indices=[list(index) for index in inp_markers],
                dims=list(structures.dims) if isinstance(structures, AtomsNDArray)
                     else ["structure", "frame"],
                coords={name: values.tolist() for name, values in structures.coords.items()}
                       if isinstance(structures, AtomsNDArray) else {},
            )
        else:
            if isinstance(structures, AtomsNDArray):
                if not self.ignore_previous_selections:
                    curr_markers = structures.markers
                else:
                    curr_markers = structures.init_markers
                frames = structures.get_marked_structures(markers=curr_markers)
            else:  # assume it is just a plain list of Atoms
                frames = structures
            num_frames = len(frames)
            inp_shape, inp_markers = None, None

        # - create workers
        for i, worker in enumerate(workers):
            worker.directory = self.directory / f"w{i}"
            worker.input_layout = input_layout
            if self.batchsize is not None:
                worker.batchsize = self.batchsize
            # if self.share_wdir and worker.scheduler.is_direct:
            if self.share_wdir:
                worker._share_wdir = True
            if self.retain_info:
                worker._retain_info = True
        num_workers = len(workers)

        if num_workers == 1:
            workers[0].directory = self.directory

        # - run workers
        worker_status = []
        for i, worker in enumerate(workers):
            flag_fpath = worker.directory / "FINISHED"
            self._print(f"run worker {i} for {num_frames} nframes")
            if not flag_fpath.exists():
                worker.run(frames)
                worker.inspect(resubmit=True)  # if not running, resubmit
                if worker.get_number_of_running_jobs() == 0:
                    # -- save flag
                    with open(flag_fpath, "w") as fopen:
                        fopen.write(f"FINISHED AT {time.asctime(time.localtime(time.time()))}.")
                    worker_status.append(True)
                else:
                    worker_status.append(False)
            else:
                with open(flag_fpath, "r") as fopen:
                    content = fopen.readlines()
                self._print(content)
                worker_status.append(True)

        output = workers
        if all(worker_status):
            if self.extract_data:
                self._print("--- extract results ---")
                # TODO: check if computations are all valid before extract?
                inp_shape, inp_markers, input_layout = get_input_layout(self.directory)
                status, computed_structures = extract_results_from_workers(
                    self.directory / "extracted",
                    workers,
                    safe_inspect=False,
                    use_archive=self.use_archive,
                    print_func=self._print,
                    debug_func=self._debug,
                )
                self.status = status
                if self.status:
                    self._print(f"extracted structures: {computed_structures}")
                    num_workers = _logical_runtime_count(workers)
                    reduce_single_worker = self.reduce_single_worker
                    if num_workers != 1:
                        reduce_single_worker = False
                    computed_structures = convert_results_to_structures(
                        computed_structures,
                        inp_shape,
                        inp_markers,
                        reduce_single_worker=reduce_single_worker,
                        merge_workers=self.merge_workers,
                        workers=workers,
                        input_layout=input_layout,
                        print_func=self._print,
                        debug_func=self._debug,
                    )
                    if self.check_scf_convergence:
                        selector = ScfSelector(scf_converged=True)
                        selector.directory = self.directory / "selected"
                        selector.select(
                            computed_structures,
                        )
                    output = computed_structures
                else:
                    ...
            else:
                self.status = "finished"
        else:
            ...

        return output


class ChainStepEarlystop(Exception): ...


def run_chain_step(
    structures,
    workers,
    directory: pathlib.Path,
    observers,
    batchsize: Optional[int] = None,
    use_archive: bool = True,
    extract_data: bool = True,
    print_func=print,
):
    """Run workers as a chain."""
    # Adjust worker directory and batchsize
    for istep, worker in enumerate(workers):
        worker.directory = directory / f"chainstep.{str(istep).zfill(2)}"
        if batchsize is not None:
            worker.batchsize = batchsize

    # Overwrite worker directory if there is only one worker
    num_workers = len(workers)
    if num_workers == 1:
        workers[0].directory = directory
    else:
        ...

    def run_one_step(worker, structures) -> bool:
        """"""
        _ = worker.run(structures)
        worker.inspect(resubmit=True)

        is_finished = False
        if worker.get_number_of_running_jobs() == 0:
            is_finished = True
        else:
            ...

        return is_finished

    is_finished, is_earlystopped = False, False

    curr_structures = structures
    for istep, worker in enumerate(workers):
        step_suffix = f"{istep:>02d}"
        print_func(f"<- ComputerChainStep.{step_suffix} ->")
        flag_fpath = worker.directory / f"FINISHED.{step_suffix}"
        stop_fpath = worker.directory / f"EARLYSTOP.{step_suffix}"
        if not flag_fpath.exists():
            is_step_finished = run_one_step(worker, curr_structures)
            if is_step_finished:
                config._print("chainstep is finished.")
                results = worker.retrieve(include_retrieved=True, use_archive=use_archive)
                (worker.directory / "extracted").mkdir(exist_ok=True)
                AtomsNDArray(results).save_file(worker.directory / "extracted" / "results.h5")
                curr_structures = [res[-1] for res in results]
                write(worker.directory / "end_frames.xyz", curr_structures)
                with open(flag_fpath, "w") as fopen:
                    fopen.write(f"{flag_fpath.name} AT {time.asctime(time.localtime(time.time()))}.")
                # Check whether we should stop at this chainstep.
                # The chain stops when there is one structure statisfying one of the observers.
                try:
                    # Check if the driver throws an earlystop, for example, lammps
                    num_structures = len(structures)
                    for i in range(num_structures):
                        if (worker.directory / f"cand{i}" / "EARLYSTOP").exists():
                            raise ChainStepEarlystop(f"Driver stops at candidate {i}")
                    # Check custom observers
                    for istep, observer in enumerate(observers):
                        for j, atoms in enumerate(curr_structures):
                            if observer.run(atoms):
                                raise ChainStepEarlystop(f"{observer.__class__.__name__} stops at candidate {j}")
                except ChainStepEarlystop as e:
                    print_func(str(e))
                    is_finished, is_earlystopped = True, True
                    content = f"{stop_fpath} AT {time.asctime(time.localtime(time.time()))}."
                    with open(stop_fpath, "w") as fopen:
                        fopen.write(content)
                    print_func(content)
                    break
            else:
                break
        else:
            curr_structures = read(worker.directory / "end_frames.xyz", ":")
            with open(flag_fpath, "r") as fopen:
                content = fopen.readlines()
            print_func(content)
            if stop_fpath.exists():
                with open(stop_fpath, "r") as fopen:
                    content = fopen.readlines()
                print_func(content)
                is_finished, is_earlystopped = True, True
                break
    else:
        is_finished = True

    # Check status and extract data
    status = "unfinished"
    if is_finished:
        if extract_data:
            print_func("--- extract results ---")
            new_results = []
            for istep, worker in enumerate(workers):
                step_suffix = f"{istep:>02d}"
                curr_results = AtomsNDArray.from_file(worker.directory / "extracted" / "results.h5")
                # TODO: inhomogeneous trajectories?
                #       some candidates maybe stopped but some are not?
                if istep == 0:
                    for res in curr_results:
                        new_results.append(res)
                else:  # i > 0:
                    num_candidates = len(new_results)
                    for j in range(num_candidates):
                        new_results[j].extend(curr_results[j][1:])
                if is_earlystopped:
                    if (worker.directory / f"EARLYSTOP.{step_suffix}").exists():
                        with open(
                            worker.directory / f"EARLYSTOP.{step_suffix}",
                            "r",
                        ) as fopen:
                            content = fopen.readlines()
                        print_func(content)
                        break
            output = AtomsNDArray(new_results)
            print_func(f"{output =}")
        else:
            output = workers
        status = "finished"
    else:
        output = None

    return status, output


@registers.operation.register
class compute_chain(Operation):
    def __init__(
        self,
        structures,
        runtime_chain,
        *,
        observers=None,
        batchsize: Optional[int] = None,
        use_archive: bool = True,
        extract_data: bool = True,
        directory: Union[str, pathlib.Path] = "./",
    ):
        """"""
        super().__init__(input_nodes=[structures, runtime_chain], directory=directory)

        # Other parameters
        self.observers = []
        if observers is not None:
            for ob_params in observers:
                self.observers.append(create_an_observer(ob_params))
        self.batchsize = batchsize
        self.use_archive = use_archive

        self.extract_data = extract_data
        if not self.extract_data:
            raise Exception("compute_chain cannot forward workers for now.")

        return

    def forward(self, structures, runtime_chains):
        """"""
        super().forward()

        if isinstance(runtime_chains, tuple) and all(isinstance(item, Runtime) for item in runtime_chains):
            workers = create_worker_chains([runtime_chains])
        elif (
            isinstance(runtime_chains, (list, tuple))
            and runtime_chains
            and all(isinstance(chain, (list, tuple)) for chain in runtime_chains)
        ):
            workers = create_worker_chains(runtime_chains)
        else:
            raise TypeError("compute_chain requires a RuntimeChainVariable or explicit runtime chains.")

        num_chains = len(workers)

        chain_status, chain_outputs = [], []
        for ichain, chain in enumerate(workers):
            chain_suffix = f"{ichain:>02d}"
            chain_directory = self.directory / f"w.{chain_suffix}"
            if num_chains == 1:
                chain_directory = self.directory
            self._print(f"! Running ComputerChain.{chain_suffix}")
            status, output = run_chain_step(
                structures=structures,
                workers=chain,
                directory=chain_directory,
                observers=self.observers,
                batchsize=self.batchsize,
                use_archive=self.use_archive,
                print_func=self._print,
            )
            chain_status.append(status)
            if output is not None:
                chain_outputs.append(output.tolist())
            else:
                chain_outputs.append(output)

        if all([s == "finished" for s in chain_status]):
            output = AtomsNDArray(chain_outputs)
            self.status = "finished"
            self._print(f"compute_chain results: {output}")
        else:
            output = None

        return output


def extract_results_from_worker_chain(workers, use_archive: bool = True, print_func=print, debug_func=print):
    """"""
    new_results = []
    for i, worker in enumerate(workers):
        print_func(f"{worker.directory=}")
        curr_results = worker.retrieve(include_retrieved=True, use_archive=use_archive)
        # TODO: inhomogeneous trajectories?
        if i == 0:
            for res in curr_results:
                new_results.append(res)
        else:  # i > 0:
            num_candidates = len(new_results)
            for j in range(num_candidates):
                new_results[j].extend(curr_results[j][1:])
    output = AtomsNDArray(new_results)

    return output


@registers.operation.register
class extract_chain(Operation):
    def __init__(self, compute, merge_workers: bool = False, directory="./") -> None:
        """"""
        super().__init__(input_nodes=[compute], directory=directory)

        self.merge_workers = merge_workers

        return

    def forward(self, computers) -> AtomsNDArray:
        """"""
        super().forward()

        cache_fpath = self.directory / "extracted" / "cache.h5"
        cache_fpath.parent.mkdir(parents=True, exist_ok=True)
        if not cache_fpath.exists():
            results = []
            for icomp, computer in enumerate(computers):
                workers = computer.value
                for iwork, worker in enumerate(workers):
                    worker.directory = computer.directory / f"chainstep.{iwork:>02d}"
                comp_results = extract_results_from_worker_chain(
                    workers=workers,
                    use_archive=True,
                    print_func=self._print,
                    debug_func=self._debug,
                )
                self._print(f"{icomp=} {comp_results=}")
                results.append(comp_results.tolist())

            if not self.merge_workers:
                # BUG: If the input is a list of AtomsNDArray,
                #      the converted shape is a bit strange.
                output = AtomsNDArray(results)
            else:
                output = AtomsNDArray(list(itertools.chain(*results)))
            # TODO: Check if dump succeeds, exit when failed.
            output.save_file(cache_fpath)
            self._print(f"{output=}")
        else:
            output = AtomsNDArray.from_file(cache_fpath)
            self._print(f"{output=}")
        self.status = "finished"

        return output


@registers.operation.register
class extract_cache(Operation):
    """Extract results from finished (cache) calculation wdirs.

    This is useful when reading results from manually created structures.

    """

    def __init__(
        self,
        compute=None,
        cache_wdirs: Optional[list[Union[str, pathlib.Path]]] = None,
        save_h5: bool = True,
        directory: Union[str, pathlib.Path] = "./",
        n_jobs: int = config.NJOBS,
    ) -> None:
        """"""
        super().__init__(input_nodes=[] if compute is None else [compute], directory=directory)

        if not cache_wdirs:
            raise ValueError("extract_cache requires at least one cache directory.")
        self.cache_wdirs = cache_wdirs

        self.save_h5 = save_h5

        self.n_jobs = n_jobs

        return

    @CustomTimer(name="extract_cache", func=config._debug)
    def forward(self, workers: Optional[list[DriverBasedWorker]] = None):
        """"""
        super().forward()

        # Broadcast workers
        num_wdirs = len(self.cache_wdirs)
        workers = [] if workers is None else workers
        num_workers = len(workers)
        if num_workers not in (0, 1, num_wdirs):
            raise ValueError("Found inconsistent number of cache dirs and workers.")

        # Use driver to read results
        cache_data = self.directory / "cache_data.h5"
        if not cache_data.exists():
            # TODO: whether check convergence?
            self._print(f"read trajectories from cache wdirs using {self.n_jobs} processes...")
            trajectories = Parallel(n_jobs=self.n_jobs)(
                delayed(self._read_trajectory)(curr_wdir, workers[0 if num_workers == 1 else i] if workers else None)
                for i, curr_wdir in enumerate(self.cache_wdirs)
            )
            trajectories = AtomsNDArray(data=trajectories)
            if self.save_h5:
                trajectories.save_file(cache_data)
        else:
            self._print("read cache...")
            trajectories = AtomsNDArray.from_file(cache_data)
        self._print(f"{trajectories.shape =}")
        if len(trajectories.shape) == 2 and trajectories.shape[0] <= 10:
            for i, traj in enumerate(trajectories):
                traj_without_none = [s for s in traj if s is not None]
                self._print(f"trajectory {i:>8d}: {len(traj_without_none)}")
        elif len(trajectories.shape) == 3 and trajectories.shape[0] <= 10:
            for i, rep_trajs in enumerate(trajectories):
                for j, traj in enumerate(rep_trajs):
                    traj_without_none = [s for s in traj if s is not None]
                    self._print(f"replica {i:>8d}/{j}: {len(traj_without_none)}")

        self.status = "finished"

        return trajectories

    @staticmethod
    def _read_trajectory(wdir, worker):
        from gdpx.data.trajectories import read_cached_trajectories

        trajectories = read_cached_trajectories(wdir, worker=worker)
        # Preserve the historical shape for explicit raw calculation directories.
        is_raw = (len(trajectories) == 1 and
                  trajectories[0][0].info["trajectory_id"] == str(pathlib.Path(wdir).resolve()))
        return trajectories[0] if worker is not None and is_raw else trajectories


@registers.operation.register
class extract(Operation):
    """Extract dynamics trajectories from a drive-node's worker."""

    def __init__(
        self,
        compute,
        merge_workers: bool = False,
        reduce_single_worker: bool = True,
        use_archive: bool = True,
        check_scf_convergence: bool = False,
        use_compact: bool = True,
        directory="./",
    ) -> None:
        """Init an extract operation.

        Args:
            compute: Any node forwards a list of workers.
            merge_workers: Whether merge results from different workers togather.
            reduce_single_worker: Whether squeeze the worker axis for one worker.
            use_archive: Whether archive computation folders after all workers finished.
            use_compact: Whether save all results in one compact file.

        """
        super().__init__(input_nodes=[compute], directory=directory)

        self.merge_workers = merge_workers
        self.reduce_single_worker = reduce_single_worker

        self.use_archive = use_archive
        self.check_scf_convergence = check_scf_convergence

        self.use_compact = use_compact

        return

    def forward(self, workers: list[DriverBasedWorker]) -> AtomsNDArray:
        """
        Args:
            workers: ...

        Returns:
            AtomsNDArray.

        """
        super().forward()

        self.workers = workers  # for operations to access

        # - shape
        inp_shape, inp_markers, input_layout = get_input_layout(self.input_nodes[0].directory)

        # - extract results
        if self.use_compact:
            extract_func = extract_results_from_workers_compact
        else:
            extract_func = extract_results_from_workers
        status, computed_structures = extract_func(
            self.directory,
            workers,
            use_archive=self.use_archive,
            print_func=self._print,
            debug_func=self._debug,
        )
        if status:
            self._print(f"extracted structures: {computed_structures}")
            num_workers = _logical_runtime_count(workers)
            reduce_single_worker = self.reduce_single_worker
            if num_workers != 1:
                reduce_single_worker = False
            computed_structures = convert_results_to_structures(
                computed_structures,
                inp_shape,
                inp_markers,
                reduce_single_worker=reduce_single_worker,
                merge_workers=self.merge_workers,
                workers=workers,
                input_layout=input_layout,
                print_func=self._print,
                debug_func=self._debug,
            )
            if self.check_scf_convergence:
                selector = ScfSelector(scf_converged=True)
                selector.directory = self.directory / "selected"
                selector.select(
                    computed_structures,
                )

        self.status = status

        return computed_structures
