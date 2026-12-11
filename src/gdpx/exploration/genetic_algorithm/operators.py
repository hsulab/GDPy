import copy
import inspect
from typing import Any

from ..population.comparators import COMPARATORS
from .crossover import PeriodicCutAndSpliceCrossover
from .mutation.bounce import BounceMutation
from .mutation.cluster import ClusterRattleMutation
from .mutation.cluster_rotation import ClusterRotationMutation
from .mutation.exchange import ExchangeMutation
from .mutation.group_rattle import GroupRattleMutation
from .mutation.mirror import MirrorMutation
from .mutation.multi_move import MultiMoveMutation
from .mutation.soft import SoftMutation
from .mutation.strain import StrainMutation
from .mutation.multi_swap import MultiSwapMutation

CROSSOVERS: dict[str, Any] = dict(
    cut_and_splice=PeriodicCutAndSpliceCrossover,
)

MUTATIONS: dict[str, Any] = dict(
    # GDPy implementations of ASE-GA-compatible mutations
    mirror=MirrorMutation,
    multi_move=MultiMoveMutation,
    soft=SoftMutation,
    strain=StrainMutation,
    # Custom mutations
    bounce=BounceMutation,
    cluster_rattle=ClusterRattleMutation,
    cluster_rotation=ClusterRotationMutation,
    exchange=ExchangeMutation,
    group_rattle=GroupRattleMutation,
    multi_swap=MultiSwapMutation,
)

GENETIC_OPERATORS: dict[str, dict[str, Any]] = dict(
    comparator=COMPARATORS,
    crossover=CROSSOVERS,
    mutation=MUTATIONS,
)


def instantiate_a_genetic_operator(
    category: str,
    op_params: dict,
    specific_params: dict,
):
    """Instantiate operators such as comparator, crossover, and mutation.

    Args:
        op_params: Operator parameters loaded from input file.
        specific_params: Operator parameters obtained based on system.

    Returns:
        An instance of an operator that can be used in the genetic.

    """
    assert category in GENETIC_OPERATORS, f"Genetic operator category {category} is not found."

    op_params = copy.deepcopy(op_params)
    from gdpx.sampling.restraints import reject_legacy_geometry, normalise_connectivity, bind_genetic_restraints
    if category != 'comparator':
        reject_legacy_geometry(op_params)
        restraints = op_params.pop('restraints', specific_params.get('restraints'))
        connectivity = normalise_connectivity(op_params.pop('connectivity', None), specific_params.get('connectivity'))
        if 'graph_neigh_ratio' in op_params:
            raise ValueError('Use connectivity.bond_scale instead of graph_neigh_ratio.')
    if "rng" in op_params:
        raise ValueError("Operator RNGs are managed by the GA engine; remove the 'rng' option.")
    if "n_top" in op_params:
        raise ValueError("n_top is removed from GA configuration; mobile atoms are selected by search-space roles.")
    if "scope" in op_params:
        scope = op_params.pop("scope")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a nonempty group expression.")
        if "group" in op_params and op_params["group"] != scope:
            raise ValueError("scope conflicts with the legacy group alias.")
        op_params["group"] = scope
    search_space = specific_params.get("search_space")
    group = op_params.pop("group", None) if search_space is not None else None
    method = op_params.pop("method", None)
    if category == "mutation" and method in {"rattle", "swap"}:
        replacement = {"rattle": "multi_move", "swap": "multi_swap"}[method]
        raise ValueError(f"Mutation {method!r} was renamed to {replacement!r}; use fraction and max_disp where applicable.")
    if category == "mutation" and method == "rattle_buffer":
        raise ValueError("Mutation 'rattle_buffer' was renamed to 'group_rattle'.")
    if category == "crossover" and method in {
        "periodic_cut_and_splice", "cluster_cut_and_splice", "cut_and_splice_cluster"
    }:
        raise ValueError(
            f"Crossover {method!r} is no longer supported; use 'cut_and_splice' "
            "with system.periodic=true and system.preserve_fragments=true "
            "for isolated clusters."
        )
    if method is None:
        raise Exception(f"There is no operator {method}.")

    op_cls = GENETIC_OPERATORS[category].get(method, None)
    if op_cls is None:
        raise Exception(f"Operator {method} is not found in {category} if {GENETIC_OPERATORS[category].keys()}.")

    sig = inspect.signature(op_cls.__init__)
    init_args = [
        name
        for name, param in sig.parameters.items()
        # skip `self` and *args/**kwargs
        if name != "self"
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    for k, v in specific_params.items():
        if k in init_args:
            op_params.update(**{k: v})
    if search_space is not None and "group" in sig.parameters:
        op_params["group"] = "active"
    op = op_cls(**op_params)
    if search_space is not None:
        from ..population.operators import bind_genetic_group
        bind_genetic_group(op, search_space, group)

    if category != 'comparator':
        bind_genetic_restraints(op, restraints, connectivity, search_space, group)
    return op
