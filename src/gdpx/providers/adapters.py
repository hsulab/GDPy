"""Small reusable adapters for provider-owned manager and trainer implementations.

The adapters contain no global registry or name-based dispatch.  A provider
declares the exact implementation class it owns, keeping plugin boundaries
explicit while older manager classes complete their API migration.
"""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass
from typing import Any, Mapping
from types import MappingProxyType

from .capabilities import CapabilityKind
from .errors import MaterializationError
from .provider import Provider
from .specs import freeze, thaw
from .targets import AseCalculatorMaterialization, LammpsPotentialMaterialization


def _load(module: str, attribute: str):
    return getattr(importlib.import_module(module), attribute)


@dataclass(frozen=True)
class BackendSelection:
    """Declare supported implementations and their deterministic default."""

    default_backend: str
    backends: Mapping[str, Any]

    def __post_init__(self):
        if self.default_backend not in self.backends:
            raise ValueError("Default backend must have a declared implementation.")
        object.__setattr__(self, "backends", MappingProxyType(dict(self.backends)))

    def select_backend(self, backend=None):
        selected = self.default_backend if backend is None else backend
        if selected not in self.backends:
            raise MaterializationError(
                f"Unsupported backend {selected!r}; supported backends: {', '.join(self.backends)}."
            )
        return selected


@dataclass(frozen=True)
class BackendMaterializer(BackendSelection):
    def materialize(self, potential, target=None, *, backend=None, **context):
        selected = self.select_backend(backend)
        return self.backends[selected].materialize(potential, target, **context)


@dataclass(frozen=True)
class BackendFactory(BackendSelection):
    def create(self, parameters, *, backend=None, **context):
        selected = self.select_backend(backend)
        return self.backends[selected].create(parameters, **context)


def select_backend(materializer, backend=None):
    if isinstance(materializer, BackendSelection):
        return materializer.select_backend(backend)
    default = getattr(materializer, "backend", None)
    if backend is not None and backend != default:
        raise MaterializationError(
            f"Unsupported backend {backend!r}; supported backends: {default or 'not declared'}."
        )
    return default


def select_interface(materializer, interface=None, *, backend=None):
    """Validate interface selection against the chosen implementation."""
    if isinstance(materializer, BackendMaterializer):
        selected = materializer.select_backend(backend)
        return select_interface(materializer.backends[selected], interface)
    choices = getattr(materializer, "interfaces", ("default",))
    selected = "default" if interface is None else interface
    if selected not in choices:
        raise MaterializationError(
            f"Unsupported interface {selected!r}; supported interfaces: {', '.join(choices)}."
        )
    return selected


def prepare_ase_calculator(calculator):
    # ASE owns ionic motion; a LAMMPS calculator must only evaluate the geometry.
    from .lammps.execution import Lammps

    if isinstance(calculator, Lammps):
        calculator.set(task="spc", steps=0, dynamics="", read_restart=None)
    return calculator


@dataclass(frozen=True)
class ManagerModifierFactory:
    module: str
    manager_class: str
    backend: str = "ase"

    def create(self, parameters, **context):
        manager = _load(self.module, self.manager_class)()
        params = copy.deepcopy(dict(parameters))
        params["backend"] = self.backend
        manager.register_calculator(params)
        return manager.calc


@dataclass(frozen=True)
class ProviderPotential:
    provider: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", freeze(self.parameters))


@dataclass(frozen=True)
class ProviderPotentialFactory:
    provider: str

    def create(self, parameters: Mapping[str, Any], **context: Any) -> ProviderPotential:
        copied = copy.deepcopy(dict(parameters))
        copied.pop("backend", None)
        copied.pop("version", None)
        return ProviderPotential(self.provider, copied)


@dataclass(frozen=True)
class ManagerMaterializer:
    provider: str
    module: str
    manager_class: str
    backend: str
    interfaces: tuple[str, ...] = ("default",)

    def materialize(self, potential: ProviderPotential, target: str | None = None, *, interface=None, **context: Any):
        if not isinstance(potential, ProviderPotential) or potential.provider != self.provider:
            raise TypeError(f"Expected ProviderPotential for {self.provider!r}.")
        manager = _load(self.module, self.manager_class)()
        parameters = thaw(potential.parameters)
        parameters["backend"] = self.backend
        selected_interface = select_interface(self, interface)
        if self.interfaces != ("default",):
            parameters["interface"] = selected_interface
        manager.register_calculator(parameters)
        if target == "ase.calculator":
            return AseCalculatorMaterialization(prepare_ase_calculator(manager.calc))
        if target == "lammps.potential":
            calculator = manager.calc
            commands = []
            pair_style = getattr(calculator, "pair_style", None)
            pair_coeff = getattr(calculator, "pair_coeff", None)
            if pair_style:
                commands.append(f"pair_style {pair_style}")
            if pair_coeff:
                values = pair_coeff if isinstance(pair_coeff, (list, tuple)) else (pair_coeff,)
                commands.extend(f"pair_coeff {value}" for value in values)
            return LammpsPotentialMaterialization(
                commands=tuple(commands),
                metadata={"provider": self.provider},
                calculator=calculator,
            )
        raise ValueError(f"Unsupported materialization target {target!r}.")


@dataclass(frozen=True)
class TrainerFactory:
    module: str
    trainer_class: str

    def create(self, parameters: Mapping[str, Any], **context: Any):
        return _load(self.module, self.trainer_class)(**copy.deepcopy(dict(parameters)))


@dataclass(frozen=True)
class ExecutorFactory:
    """Instantiate one explicitly declared driver or reactor class."""

    module: str
    executor_class: str
    method: str
    target: str

    def create(self, parameters: Mapping[str, Any], **context: Any):
        materialization = context["materialization"]
        calculator = materialization.calculator
        params = copy.deepcopy(dict(parameters))
        params["task"] = self.method
        ignore_convergence = params.pop("ignore_convergence", False)
        random_seed = params.pop("random_seed", None)
        return _load(self.module, self.executor_class)(
            calculator,
            params,
            directory=getattr(calculator, "directory", "./"),
            ignore_convergence=ignore_convergence,
            random_seed=random_seed,
        )


def add_capabilities(
    provider: Provider,
    kind: CapabilityKind,
    implementations: Mapping[str, object],
) -> Provider:
    capabilities = {key: dict(value) for key, value in provider.capabilities.items()}
    capabilities.setdefault(kind, {}).update(implementations)
    return Provider(provider.name, provider.version, capabilities)


def manager_provider(
    name: str,
    manager_module: str,
    manager_class: str,
    targets: Mapping[str, str | tuple[str, ...]],
    trainer: tuple[str, str] | None = None,
    *,
    interfaces: tuple[str, ...] = ("default",),
) -> Provider:
    """Build a descriptor from implementation paths declared by one provider."""
    capabilities: dict[CapabilityKind, dict[str, object]] = {
        CapabilityKind.POTENTIAL: {"default": ProviderPotentialFactory(name)},
        CapabilityKind.MATERIALIZER: {
            target: BackendMaterializer(
                backend if isinstance(backend, str) else backend[0],
                {
                    item: ManagerMaterializer(name, manager_module, manager_class, item, interfaces)
                    for item in ((backend,) if isinstance(backend, str) else backend)
                },
            )
            for target, backend in targets.items()
        },
    }
    if trainer is not None:
        capabilities[CapabilityKind.TRAINER] = {
            "default": TrainerFactory(*trainer)
        }
    return Provider(name=name, version="2", capabilities=capabilities)
