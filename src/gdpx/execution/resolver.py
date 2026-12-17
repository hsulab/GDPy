"""Compose provider capabilities into executable runtimes."""

import importlib
from dataclasses import replace
from typing import Any, Mapping, Union

from gdpx.providers.adapters import BackendFactory, BackendMaterializer, select_backend, select_interface
from gdpx.providers.capabilities import CapabilityKind
from gdpx.providers.configuration import RuntimeConfig, resolve_executor_parameters
from gdpx.providers.errors import MaterializationError, MissingCapabilityError
from gdpx.providers.specs import Materialization, thaw
from gdpx.providers.targets import AseCalculatorMaterialization, LammpsModifier, LammpsPotentialMaterialization

from .runtime import Runtime


class RuntimeResolver:
    def __init__(self, providers: Any) -> None:
        self.providers = providers

    def resolve(self, value: Union[RuntimeConfig, Mapping[str, Any]]) -> Runtime:
        config = value if isinstance(value, RuntimeConfig) else RuntimeConfig.from_mapping(value)
        executor_factory = self.providers.require(
            config.executor.provider, CapabilityKind.EXECUTOR, config.executor.method
        )
        if hasattr(executor_factory, "resolve_composite"):
            return executor_factory.resolve_composite(config, self)
        potential_factory = self.providers.require(
            config.potential.provider,
            CapabilityKind.POTENTIAL,
            config.potential.method or "default",
        )
        potential = potential_factory.create(thaw(config.potential.parameters))
        executor_parameters = resolve_executor_parameters(
            thaw(config.executor.parameters), config.executor.method
        )
        target = getattr(executor_factory, "target", None)
        modifier_instances = ()
        if target is None:
            if config.potential.backend is not None:
                raise MaterializationError("Legacy executor does not support explicit potential.backend.")
            if config.potential.interface not in (None, "default"):
                raise MaterializationError("Executor does not support potential.interface.")
            materialization = Materialization(
                target=f"{config.executor.provider}.legacy",
                payload=getattr(potential, "calc", potential),
            )
            executor = executor_factory.create(executor_parameters, potential=potential)
        else:
            try:
                materializer = self.providers.require(
                    config.potential.provider, CapabilityKind.MATERIALIZER, target
                )
            except MissingCapabilityError as error:
                raise MaterializationError(
                    f"Potential {config.potential.provider!r}/{config.potential.method or 'default'} "
                    f"cannot materialize target {target!r} required by executor "
                    f"{config.executor.provider!r}/{config.executor.method!r}."
                ) from error
            selected = select_backend(materializer, config.potential.backend)
            interface = select_interface(materializer, config.potential.interface, backend=selected)
            config = replace(config, potential=replace(config.potential, backend=selected))
            try:
                kwargs = {"backend": selected} if isinstance(materializer, BackendMaterializer) else {}
                if config.potential.interface is not None:
                    kwargs["interface"] = interface
                materialization = materializer.materialize(potential, target, **kwargs)
            except MaterializationError:
                raise
            except Exception as error:
                raise MaterializationError(
                    f"Failed to materialize {config.potential.provider!r} for target {target!r}: {error}"
                ) from error
            modifier_instances, config = self._create_modifiers(config)
            materialization = self._apply_modifiers(materialization, target, modifier_instances)
            executor = executor_factory.create(
                executor_parameters,
                potential=potential,
                materialization=materialization,
            )
        return Runtime(
            potential=config.potential_spec(),
            materialization=materialization,
            executor=executor,
            modifiers=config.modifier_specs(),
            config=config,
            provider_potential=potential,
            modifier_instances=modifier_instances if target is not None else (),
            scheduler=self.resolve_scheduler(config),
        )

    def resolve_scheduler(self, config):
        scheduler_config = config.scheduler
        if scheduler_config is None:
            from gdpx.execution.schedulers.direct import DirectScheduler

            scheduler = DirectScheduler()
        else:
            scheduler_provider = scheduler_config.provider
            scheduler_method = scheduler_config.method or "default"
            scheduler_parameters = thaw(scheduler_config.parameters)
            scheduler_factory = self.providers.require(
                scheduler_provider, CapabilityKind.SCHEDULER, scheduler_method
            )
            scheduler = scheduler_factory.create(scheduler_parameters, providers=self.providers)
        transport_config = None if scheduler_config is None else scheduler_config.transport
        if transport_config is not None:
            transport_factory = self.providers.require(
                transport_config.provider,
                CapabilityKind.TRANSPORT,
                transport_config.method or "default",
            )
            scheduler = transport_factory.create(
                thaw(transport_config.parameters),
                providers=self.providers,
                scheduler=scheduler,
            )
        return scheduler

    def _create_modifiers(self, config):
        instances = []
        resolved = []
        for component in config.modifiers:
            factory = self.providers.require(
                component.provider, CapabilityKind.MODIFIER, component.method or "default"
            )
            selected = select_backend(factory, component.backend)
            kwargs = {"backend": selected} if isinstance(factory, BackendFactory) else {}
            instances.append(factory.create(thaw(component.parameters), **kwargs))
            resolved.append(replace(component, backend=selected))
        return tuple(instances), replace(config, modifiers=tuple(resolved))

    @staticmethod
    def _apply_modifiers(materialization, target, modifiers):
        if not modifiers:
            return materialization
        if target == "lammps.potential" and isinstance(materialization, LammpsPotentialMaterialization):
            if all(isinstance(modifier, LammpsModifier) for modifier in modifiers):
                return replace(materialization, modifiers=(*materialization.modifiers, *modifiers))
        if target == "ase.calculator" and any(isinstance(modifier, LammpsModifier) for modifier in modifiers):
            raise MaterializationError("LAMMPS modifiers require a LAMMPS executor, not an ASE executor.")
        if target != "ase.calculator" or not isinstance(materialization, AseCalculatorMaterialization):
            raise MaterializationError(
                f"Modifiers are not supported by materialization target {target!r}; "
                "select an ASE executor or install a target-specific modifier provider."
            )
        from gdpx.providers.ase.backend import EnhancedCalculator

        calculator = EnhancedCalculator([materialization.calculator, *modifiers])
        return AseCalculatorMaterialization(calculator, materialization.artifacts)


def resolve_runtime(value, providers=None) -> Runtime:
    if providers is None:
        provider_module = importlib.import_module("gdpx.providers.manager")
        providers = provider_module.get_provider_manager()
    return RuntimeResolver(providers).resolve(value)
