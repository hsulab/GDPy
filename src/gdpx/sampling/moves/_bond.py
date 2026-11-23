"""MC region, transaction and history wrapper around bond-change geometry."""

import copy

from gdpx.structures.geometry.bond_change import BOND_CHANGE_VERSION

from gdpx.sampling.moves.operator import BaseMCOperator


class BondOperator(BaseMCOperator):
    """Shared MC transaction and region integration for the two bond moves."""

    geometry_version = BOND_CHANGE_VERSION

    def __init__(self, settings, **kwargs):
        self.settings = settings
        self.particles = list(self.settings["particles"])
        super().__init__(**kwargs)
        from gdpx.sampling.restraints import connectivity_policy
        self.fragment_policy = connectivity_policy(self.connectivity)

    def as_dict(self):
        return dict(super().as_dict(), **copy.deepcopy(self.settings))
