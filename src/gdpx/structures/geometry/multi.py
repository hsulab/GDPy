"""Shared particle selection and geometry for multi-particle proposals."""
import itertools

import networkx as nx
import numpy as np


def validate_fraction(fraction):
    if isinstance(fraction, bool) or not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('fraction must be finite and in (0, 1].')


def validate_max_disp(max_disp):
    if isinstance(max_disp, bool) or not np.isfinite(max_disp) or max_disp <= 0:
        raise ValueError('max_disp must be finite and positive.')


def select_moving_groups(groups, fraction, rng, attempts=1000):
    """Bernoulli selection, conditioned on at least one selected particle."""
    if not groups:
        return []
    for _ in range(attempts):
        selected = [group for group in groups if rng.random() < fraction]
        if selected:
            return selected
    return []


def move_groups(atoms, groups, max_disp, rng):
    """Rigid translations sampled uniformly inside a ball of radius max_disp."""
    for group in groups:
        direction = rng.normal(size=3)
        length = np.linalg.norm(direction)
        while length == 0:
            direction = rng.normal(size=3)
            length = np.linalg.norm(direction)
        atoms.positions[group] += direction / length * max_disp * rng.random() ** (1 / 3)


def normalise_swap_pairs(particles):
    if particles is None:
        return None
    if not isinstance(particles, (list, tuple)) or len(particles) == 0:
        raise ValueError('particles must contain distinct species or two-species pairs.')
    if all(isinstance(p, str) for p in particles):
        pairs = list(itertools.combinations(sorted(set(particles)), 2))
    else:
        pairs = particles
    if not pairs or any(not isinstance(p, (list, tuple)) or len(p) != 2
                        or not all(isinstance(x, str) for x in p) or p[0] == p[1] for p in pairs):
        raise ValueError('particles must contain distinct species or two-species pairs.')
    return {tuple(sorted(pair)) for pair in pairs}


def select_swap_groups(entries, allowed, fraction, rng):
    """Select disjoint compatible pairs from (species, atom indices) entries.

    Request max(1, floor(fraction * N / 2)) pairs, capped by the largest
    compatible matching. N counts particles with at least one possible partner.
    Random edge weights choose among maximum-cardinality matchings.
    """
    graph = nx.Graph()
    for i, (species, _) in enumerate(entries):
        for j in range(i + 1, len(entries)):
            other = entries[j][0]
            if species != other and (allowed is None or tuple(sorted((species, other))) in allowed):
                graph.add_edge(i, j, weight=float(rng.random()))
    if not graph:
        return []
    count = max(1, int(fraction * len(graph) / 2))
    matching = sorted(tuple(sorted(pair)) for pair in nx.max_weight_matching(graph, maxcardinality=True))
    rng.shuffle(matching)
    return [(entries[i][1], entries[j][1]) for i, j in matching[:count]]


def swap_groups(atoms, pairs):
    """Exchange particle centers by rigid translation, retaining internal geometry."""
    for first, second in pairs:
        shift = atoms.positions[second].mean(axis=0) - atoms.positions[first].mean(axis=0)
        atoms.positions[first] += shift
        atoms.positions[second] -= shift
