"""Resolve runtime constraints once per calculation, including checkpoint restarts."""
import json
import os
import tempfile
from pathlib import Path

from gdpx.structures.groups import evaluate_constraint_expression


def static_constraint(indices):
    return ('index ' + ' '.join(map(str, indices))) if indices else 'not (tag 0 or not tag 0)'


def resolve_calculation_constraint(atoms, expression, directory, *, restart=True):
    path = Path(directory) / '_meta' / 'constraint.json'
    if not restart:
        path.unlink(missing_ok=True)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['expression'] != expression or saved['numbers'] != atoms.numbers.tolist():
            raise ValueError('Runtime constraint or atom identity changed for an existing calculation.')
        return static_constraint(saved['indices'])
    if expression is None:
        return None
    _, indices = evaluate_constraint_expression(atoms, expression)
    if any(index < 0 or index >= len(atoms) for index in indices):
        raise ValueError('Runtime constraint selects an atom index outside the candidate.')
    record = dict(expression=expression, indices=sorted(indices), numbers=atoms.numbers.tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(record, stream)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return static_constraint(record['indices'])


def saved_calculation_constraint(directory, fallback):
    path = Path(directory) / '_meta' / 'constraint.json'
    return static_constraint(json.loads(path.read_text())['indices']) if path.exists() else fallback
