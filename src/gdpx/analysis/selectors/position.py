"""Filter whole structures by the positions of an atom group."""

from numbers import Real

import numpy as np

from gdpx.structures.geometry.wrapping import validate_wrap_interval, wrap_fractional
from gdpx.structures.groups import evaluate_group_expression

from .selector import BaseSelector


class PositionSelector(BaseSelector):
    """Keep a frame only when every selected atom is inside an inclusive range."""

    name = "position"
    default_parameters = {}

    def __init__(self, range, group_expression=None, component="z",
                 coordinate_system="cartesian", wrap=True, **kwargs):
        super().__init__(**kwargs)
        if self.group_by is not None:
            raise ValueError("Position selection filters individual frames; group_by is not supported.")
        if group_expression is not None and (
            not isinstance(group_expression, str) or not group_expression.strip()
        ):
            raise ValueError("group_expression must be a non-empty string or null (all atoms).")
        if component not in ("x", "y", "z"):
            raise ValueError("Position component must be x, y, or z.")
        if coordinate_system not in ("cartesian", "fractional"):
            raise ValueError("coordinate_system must be cartesian or fractional.")
        if (not isinstance(range, (list, tuple)) or len(range) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) for v in range)
                or not np.isfinite(range).all() or range[0] > range[1]):
            raise ValueError("Position range must contain two finite numbers with lower <= upper.")
        if wrap is False:
            interval = None
        elif wrap is True:
            interval = (0.0, 1.0)
        else:
            if (not isinstance(wrap, (list, tuple))
                    or any(isinstance(v, bool) or not isinstance(v, Real) for v in wrap)):
                raise ValueError("wrap must be boolean or a one-cell fractional interval.")
            interval = validate_wrap_interval(wrap)
        self.group_expression = group_expression
        self.component = ("x", "y", "z").index(component)
        self.coordinate_system = coordinate_system
        self.bounds = tuple(float(v) for v in range)
        self.wrap_interval = interval

    def _mark_structures(self, data):
        selected = []
        rejected_empty = rejected_nonfinite = 0
        for marker in np.argwhere(data.markers).tolist():
            atoms = data[tuple(marker)]
            indices = evaluate_group_expression(atoms, self.group_expression)
            if not indices:
                rejected_empty += 1
                continue
            positions = atoms.positions[indices]
            if not np.isfinite(positions).all():
                rejected_nonfinite += 1
                continue
            if self.coordinate_system == "fractional" or (
                self.wrap_interval is not None and atoms.pbc.any()
            ):
                cell = np.asarray(atoms.cell)
                if not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
                    raise ValueError(
                        f"Position selection at {marker} requires a finite, nonsingular cell "
                        "for fractional coordinates or periodic wrapping."
                    )
                fractional = np.linalg.solve(cell.T, positions.T).T
                if self.wrap_interval is not None:
                    fractional[:, atoms.pbc] = wrap_fractional(
                        fractional[:, atoms.pbc], self.wrap_interval
                    )
                positions = (fractional if self.coordinate_system == "fractional"
                             else fractional @ cell)
            values = positions[:, self.component]
            # Keep inclusive endpoints stable after fractional wrapping/solves.
            if np.all((values >= self.bounds[0] - 1e-12)
                      & (values <= self.bounds[1] + 1e-12)):
                selected.append(marker)
        data.markers = selected
        if rejected_empty or rejected_nonfinite:
            self._print(
                f"Position filter rejected {rejected_empty} frame(s) with an empty atom group "
                f"and {rejected_nonfinite} frame(s) with nonfinite group coordinates."
            )
