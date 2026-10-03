"""Cost evidence must exclude cache/smoke and propagate unknown stages."""
import unittest
from ptdialect.costs import build_cost_table, feature_cost


def event(name, computed=200, seconds=20, audio=100):
    return {"identity": {"feature": name, "device": "cpu", "max_seconds": 10,
                         "model_id": "fixture", "revision": "fixture-revision"},
            "computed": computed, "rows": computed, "inference_seconds": seconds,
            "processed_audio_seconds": audio, "model_load_seconds": 50}


class CostTests(unittest.TestCase):
    def test_selects_largest_uncached_sample_not_fast_cache_or_smoke(self):
        smaller = event("whisper", 100, 1, 100)
        larger = event("whisper", 200, 20, 100)
        cache = event("whisper", 0, .0001, 0)
        smoke = event("whisper", 1000, .0001, 100); smoke["synthetic"] = True
        table = build_cost_table([smaller, larger, cache, smoke])
        cost = feature_cost("whisper", table)
        self.assertTrue(cost["known"])
        self.assertEqual(cost["estimated_rtf"], .2)
        self.assertEqual(cost["provenance"][0]["event_line"], 2)

    def test_composite_adds_frontend_costs(self):
        table = build_cost_table([event("xlsr", seconds=10), event("wavlm", seconds=4), event("whisper", seconds=20)])
        cost = feature_cost("multi_encoder", table)
        self.assertAlmostEqual(cost["estimated_rtf"], .34)
        self.assertEqual(len(cost["provenance"]), 3)

    def test_missing_asr_or_encoder_cost_never_becomes_zero(self):
        table = build_cost_table([event("acoustic", seconds=.3)])
        for feature in ("acoustic_text", "text_char", "phone_ngram", "multi_encoder", "ecapa"):
            with self.subTest(feature=feature):
                cost = feature_cost(feature, table)
                self.assertFalse(cost["known"])
                self.assertIsNone(cost["estimated_rtf"])

    def test_small_or_different_duration_events_remain_unknown(self):
        short = event("whisper"); short["identity"]["max_seconds"] = 3
        table = build_cost_table([event("whisper", computed=10), short])
        self.assertFalse(feature_cost("whisper", table)["known"])


if __name__ == "__main__":
    unittest.main()
