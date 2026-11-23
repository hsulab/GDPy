"""MC wrapper for bond break geometry."""

from gdpx.structures.geometry.bond_change import (
    bond_break_settings, break_bond, reject_obsolete_arguments,
)

from gdpx.sampling.moves._bond import BondOperator


class BondBreakOperator(BondOperator):
    name = "bond_break"
    geometry_function = staticmethod(break_bond)

    def __init__(self, particles=None, bond=None, cutoffs=(0.0, 3.5),
                 covalent_ratio=(0.8, 1.2), products=None, acceptor=None, **kwargs):
        reject_obsolete_arguments(kwargs)
        self.fragment_mode = products is not None
        if self.fragment_mode:
            from .fragment_break import settings as fragment_settings
            settings = fragment_settings(particles, products, bond, acceptor, cutoffs, covalent_ratio)
            self.geometry_version = 5
            super().__init__(settings, **kwargs)
            return
        if acceptor is not None:
            raise ValueError('acceptor requires products for fragment-based bond_break.')
        settings = bond_break_settings(particles=particles, bond=bond, cutoffs=cutoffs,
            covalent_ratio=covalent_ratio)
        super().__init__(settings, **kwargs)

    def _propose(self, atoms, rng):
        if not self.fragment_mode:
            return super()._propose(atoms, rng)
        from .fragment_break import propose
        self._extra_info = 'BondBreak_Skipped'
        return propose(self, atoms, rng)
