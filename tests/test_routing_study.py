import json
from pathlib import Path
import tempfile
import unittest

from ptdialect.io import write_json, write_jsonl
from ptdialect.routing_study import prepare, replay


def fixture_rows(prefix):
    return [dict(id="a", speaker_id="sa", label="A", task="transcribe", reference_pt="ola mundo",
                 prediction=prefix + " a"),
            dict(id="b", speaker_id="sb", label="B", task="transcribe", reference_pt="ola mundo",
                 prediction=prefix + " b")]


class RoutingControls(unittest.TestCase):
    def test_replay_selects_real_outputs_and_unknown_uses_global(self):
        candidates = {"global": fixture_rows("global"), "special": fixture_rows("special")}
        routes = {"A": "special", "B": "global"}
        chosen, counts = replay(candidates, "global", routes, {"a": "A", "b": "unknown"}, "predicted")
        self.assertEqual([r["prediction"] for r in chosen], ["special a", "global b"])
        self.assertEqual(counts, {"special": 1, "global": 1})
        self.assertEqual(candidates["global"][0]["prediction"], "global a")

    def test_missing_prediction_cannot_use_oracle_or_reference(self):
        with self.assertRaises(ValueError):
            replay({"g": fixture_rows("g")}, "g", {"A": "g", "B": "g"}, {}, "predicted")

    def test_oracle_and_wrong_are_explicit_distinct_controls(self):
        candidates = {"g": fixture_rows("g"), "s": fixture_rows("s")}
        routes = {"A": "s", "B": "g"}
        oracle, _ = replay(candidates, "g", routes, {}, "oracle")
        wrong, _ = replay(candidates, "g", routes, {}, "wrong")
        self.assertEqual([r["prediction"] for r in oracle], ["s a", "g b"])
        self.assertEqual([r["prediction"] for r in wrong], ["g a", "s b"])

    def test_route_selection_refuses_sealed_or_conditioned_study(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            write_json(path, dict(status="completed", split="test", condition="generic", task="transcribe"))
            with self.assertRaises(ValueError):
                prepare([path])
            write_json(path, dict(status="completed", split="dev", condition="oracle", task="transcribe"))
            with self.assertRaises(ValueError):
                prepare([path])


if __name__ == "__main__":
    unittest.main()
