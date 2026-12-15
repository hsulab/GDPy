import json
import tempfile
import unittest
from pathlib import Path

from gdpx.utils.parser import parse_input_file


class InputParserTests(unittest.TestCase):
    def test_missing_explicit_input_reports_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".yaml", ".json"):
                missing = Path(directory) / ("missing" + suffix)
                for source in (missing, str(missing)):
                    with self.subTest(source=source):
                        with self.assertRaises(FileNotFoundError) as exc:
                            parse_input_file(source)
                        self.assertEqual(exc.exception.filename, str(missing))

    def test_nested_literals_and_existing_includes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            included = root / "included.json"
            included.write_text('{"steps": 200}')
            missing = str(root / "future-output.json")
            config = {"provider": "vasp", "output": missing,
                      "include": str(included), "items": [missing, str(included)]}
            expected = {"provider": "vasp", "output": missing,
                        "include": {"steps": 200}, "items": [missing, {"steps": 200}]}
            for suffix in (".yaml", ".json"):
                with self.subTest(suffix=suffix):
                    source = root / ("runtime" + suffix)
                    source.write_text(json.dumps(config))
                    self.assertEqual(parse_input_file(source), expected)

    def test_in_memory_configuration_keeps_literal_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            config = [{"output": str(Path(directory) / "future.yaml")}]
            self.assertEqual(parse_input_file(config), config)

def test_json_model_paths_are_not_configuration_includes(tmp_path):
    import json
    import yaml
    from gdpx.cli.compute import load_runtime_input

    model = tmp_path / "model.json"
    # Invalid JSON ensures the parser does not even attempt to read the artifact.
    model.write_text("model contents are opaque to the input parser")
    include = tmp_path / "executor.yaml"
    include.write_text("provider: lammps\nmethod: spc\n")
    for key, value in (("model", str(model)), ("model", [str(model)]),
                       ("models", [str(model)])):
        source = tmp_path / "runtime.yaml"
        source.write_text(yaml.safe_dump({
            "potential": {"provider": "mace", "parameters": {key: value}},
            "executor": str(include),
        }))
        parsed = load_runtime_input(source)
        assert parsed["potential"]["parameters"][key] == value
        assert parsed["executor"] == {"provider": "lammps", "method": "spc"}
