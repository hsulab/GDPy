"""Create execution workers from resolved runtimes."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Callable

from gdpx import config
from gdpx.execution.executor import SingleStructureExecutor
from gdpx.execution.reactor import BaseReactor
from gdpx.execution.runtime import Runtime
from gdpx.execution.workers.drive import DriverBasedWorker
from gdpx.execution.workers.react import ReactorBasedWorker
from gdpx.execution.workers.single import SingleWorker
from gdpx.execution.workers.worker import BaseWorker
from gdpx.providers import RuntimeConfig


RuntimeInput = Runtime | RuntimeConfig | Mapping


def _resolve(value: RuntimeInput) -> Runtime:
    if isinstance(value, Runtime):
        return value
    from gdpx.execution import resolve_runtime

    config = value if isinstance(value, RuntimeConfig) else RuntimeConfig.from_mapping(value)
    return resolve_runtime(config)


def create_worker(
    value: RuntimeInput | Sequence[RuntimeInput],
    *,
    directory="./",
    print_func: Callable = config.logger.debug,
) -> BaseWorker:
    """Create one worker from a runtime or compatible batch variants."""
    if isinstance(value, (list, tuple)):
        from gdpx.execution.workers.grouped import GroupedDriverWorker

        worker = GroupedDriverWorker(tuple(_resolve(item) for item in value))
        worker.directory = pathlib.Path(directory)
        return worker
    runtime = _resolve(value)
    dispatch = runtime.config.dispatch
    batch_size = dispatch.batch_size
    worker_kind = dispatch.worker
    share_workdir = dispatch.share_workdir
    retain_info = dispatch.retain_info

    if dispatch.pairing == "zip":
        from gdpx.execution.driver import BaseDriver
        if not isinstance(runtime.executor, BaseDriver):
            raise ValueError("Zip mapping supports driver executors only.")
    if isinstance(runtime.executor, SingleStructureExecutor):
        if runtime.config.executor.provider == "native" and runtime.config.executor.method in {
            "monte_carlo", "biased_monte_carlo", "hybrid_monte_carlo", "hybrid_biased_monte_carlo"
        }:
            from gdpx.execution.workers.monte_carlo import MonteCarloWorker
            worker = MonteCarloWorker(runtime=runtime)
        elif worker_kind == "single":
            worker = SingleWorker(runtime=runtime)
        elif worker_kind == "batch":
            worker = DriverBasedWorker(runtime=runtime)
        else:
            raise ValueError(f"Unknown driver worker kind {worker_kind!r}; expected 'batch' or 'single'.")
        worker._share_wdir = bool(share_workdir)
        worker._retain_info = bool(retain_info)
    elif isinstance(runtime.executor, BaseReactor):
        if worker_kind != "batch":
            raise ValueError("Reactor runtimes support only the 'batch' worker kind.")
        if share_workdir:
            raise ValueError("Reactor runtimes do not support dispatch.share_workdir.")
        if retain_info:
            raise ValueError("Reactor runtimes do not support dispatch.retain_info.")
        worker = ReactorBasedWorker(runtime=runtime)
    else:
        raise TypeError(f"Unsupported runtime executor {type(runtime.executor).__name__}.")

    worker.batchsize = int(batch_size)
    worker.directory = pathlib.Path(directory)
    print_func(
        f"runtime {runtime.config.potential.provider}/"
        f"{runtime.config.executor.provider}:{runtime.config.executor.method}"
    )
    return worker


def create_workers(
    values: Sequence[RuntimeInput],
    *,
    directory="./",
    print_func: Callable = config.logger.debug,
) -> list[BaseWorker]:
    """Batch compatible runtimes and choose directories from the worker count."""
    if isinstance(values, (str, bytes, Mapping, Runtime, RuntimeConfig)):
        raise TypeError("create_workers requires an explicit sequence; use create_worker for one runtime.")
    runtimes = [_resolve(value) for value in values]
    if not runtimes:
        raise ValueError("At least one runtime is required.")
    root = pathlib.Path(directory)
    from gdpx.execution.workers.grouped import GroupedDriverWorker

    groups = []
    for runtime in runtimes:
        for group in groups:
            if GroupedDriverWorker.compatible(group[0], runtime):
                group.append(runtime)
                break
        else:
            groups.append([runtime])
    if any(runtime.config.dispatch.pairing == "zip" for runtime in runtimes):
        if len(groups) != 1 or any(runtime.config.dispatch.pairing != "zip" for runtime in runtimes):
            raise ValueError("Zip mapping requires one compatible group of runtimes, "
                             "all with dispatch.pairing=zip.")
    return [
        create_worker(
            group[0] if len(group) == 1 else group,
            directory=root if len(groups) == 1 else root / f"w{index}",
            print_func=print_func,
        )
        for index, group in enumerate(groups)
    ]


def create_worker_chains(
    chains: Sequence[Sequence[RuntimeInput]],
    *,
    directory="./",
    print_func: Callable = config.logger.debug,
) -> list[list[BaseWorker]]:
    """Create explicit worker chains; each inner sequence is one ordered chain."""
    if not chains:
        raise ValueError("At least one worker chain is required.")
    root = pathlib.Path(directory)
    result = []
    for chain_index, values in enumerate(chains):
        if not values:
            raise ValueError(f"Worker chain {chain_index} is empty.")
        chain_root = root if len(chains) == 1 else root / f"chain{chain_index}"
        result.append(
            [
                create_worker(
                    value,
                    directory=chain_root / f"step{step_index}",
                    print_func=print_func,
                )
                for step_index, value in enumerate(values)
            ]
        )
    return result
