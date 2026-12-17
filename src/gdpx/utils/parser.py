#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import json
import pathlib
from typing import Any

import yaml


def parse_input_file(
    input_fpath: Any,
    write_json: bool = False,  # write readin dict to check if alright
    *,
    required: bool = True,
) -> dict:
    """Load configuration, raising for missing explicit input files.

    Recursive values are probed with required=False because strings inside
    configurations may be literal values or paths to future output files.
    """
    input_dict = None

    # Check input type
    if isinstance(input_fpath, list):
        input_dict = input_fpath
        json_path = pathlib.Path.cwd()
    elif isinstance(input_fpath, dict):
        input_dict = input_fpath
        json_path = pathlib.Path.cwd()
    else:
        if isinstance(input_fpath, str):
            input_file = pathlib.Path(input_fpath)
            json_path = input_file.parent
        elif isinstance(input_fpath, pathlib.Path):
            input_file = input_fpath
            json_path = input_file.parent
        else:
            return None

        # Load dict from a file
        try:
            if input_file.suffix == ".json":
                with open(input_file, "r") as fopen:
                    input_dict = json.load(fopen)
            elif input_file.suffix == ".yaml":
                with open(input_file, "r") as fopen:
                    input_dict = yaml.safe_load(fopen)
            else:
                ...
        except FileNotFoundError:
            if required:
                raise
            input_dict = None

    if input_dict is not None and isinstance(input_fpath, (str, pathlib.Path)):
        from gdpx.providers.plumed_template import resolve_plumed_template_paths
        resolve_plumed_template_paths(input_dict, json_path)

    # Recursively read internal json or yaml files
    if input_dict is not None:
        if isinstance(input_dict, dict):
            for key, value in input_dict.items():
                # Model artifacts may be JSON (e.g. Symmetrix), but are not
                # nested configuration files. Keep scalar/list model paths.
                if key in {"model", "models"} and (
                    isinstance(value, str)
                    or isinstance(value, list) and all(isinstance(item, str) for item in value)
                ):
                    continue
                key_dict = parse_input_file(value, write_json=False, required=False)
                if key_dict is not None:
                    input_dict[key] = key_dict
        elif isinstance(input_dict, list):
            for i, data in enumerate(input_dict):
                new_data = parse_input_file(data, write_json=False, required=False)
                if new_data is not None:
                    input_dict[i] = new_data
        else:
            raise RuntimeError(f"Unknown input `{input_dict}`.")

    if input_dict and write_json:
        with open(json_path / "params.json", "w") as fopen:
            json.dump(input_dict, fopen, indent=4)
        print("See params.json for values of all parameters...")

    return input_dict


if __name__ == "__main__":
    ...
