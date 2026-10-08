"""Cost evidence must exclude cache/smoke and propagate unknown stages."""
import unittest
import json
from pathlib import Path
import tempfile
from ptdialect.costs import build_cost_table, feature_cost,collect_embedded_events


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

    def test_checkpoint_costs_are_retained_and_matched_exactly(self):
        small, medium = event("whisper"), event("whisper", seconds=90)
        small["identity"]["model_id"] = "openai/whisper-small"
        medium["identity"]["model_id"] = "openai/whisper-medium"
        table = build_cost_table([small, medium])
        self.assertEqual(len(table["feature_variants"]["whisper"]), 2)
        self.assertEqual(feature_cost("whisper", table, [small["identity"]])["estimated_rtf"], .2)
        self.assertEqual(feature_cost("whisper", table, [medium["identity"]])["estimated_rtf"], .9)
        self.assertFalse(feature_cost('whisper',table)['known'])
        large = {**medium["identity"], "model_id": "openai/whisper-large-v3"}
        self.assertFalse(feature_cost("whisper", table, [large])["known"])
        self.assertFalse(feature_cost("whisper", table, [small["identity"], medium["identity"]])["known"])
        legacy = {"features": {"whisper": table["features"]["whisper"]}}
        self.assertFalse(feature_cost("whisper", legacy, [small["identity"]])["known"])

    def test_mlx_cost_requires_completed_real_metal_worker_evidence(self):
        gpu = event("qwen_encoder", seconds=1)
        gpu["identity"]["device"] = "mlx-metal"
        self.assertFalse(feature_cost("qwen_encoder", build_cost_table([gpu]))["known"])
        gpu.update(status="completed", worker_status="completed", metal_peak_allocated_bytes=1000,
                   worker_guard={"exit_code": 0, "reason": None})
        cost = feature_cost("qwen_encoder", build_cost_table([gpu]), [gpu["identity"]])
        self.assertAlmostEqual(cost["estimated_rtf"], .01)
        failed = dict(gpu, worker_guard={"exit_code": 0, "reason": "memory_limit"})
        self.assertFalse(feature_cost("qwen_encoder", build_cost_table([failed]))["known"])
        empty = dict(gpu, metal_peak_allocated_bytes=0)
        self.assertFalse(feature_cost("qwen_encoder", build_cost_table([empty]))["known"])

    def test_device_identity_cannot_borrow_another_device_cost(self):
        gpu = event("qwen_encoder", seconds=1)
        gpu["identity"]["device"] = "mlx-metal"
        gpu.update(status="completed", worker_status="completed", metal_peak_allocated_bytes=1000,
                   worker_guard={"exit_code": 0, "reason": None})
        table = build_cost_table([gpu])
        cpu_identity = dict(gpu["identity"], device="cpu")
        self.assertFalse(feature_cost("qwen_encoder", table, [cpu_identity])["known"])
        gpu["computed"] = 2
        self.assertFalse(feature_cost("qwen_encoder", build_cost_table([gpu]))["known"])

    def test_four_encoder_serial_estimate_requires_all_exact_component_measurements(self):
        events = [event("xlsr", seconds=10), event("wavlm", seconds=4), event("whisper", seconds=20)]
        gpu = event("qwen_encoder", seconds=1)
        gpu["identity"]["device"] = "mlx-metal"
        gpu.update(status="completed", worker_status="completed", metal_peak_allocated_bytes=1000,
                   worker_guard={"exit_code": 0, "reason": None})
        events.append(gpu)
        cost = feature_cost("multi_encoder_qwen", build_cost_table(events), [e["identity"] for e in events])
        self.assertTrue(cost["known"])
        self.assertAlmostEqual(cost["estimated_rtf"], .35)

    def test_owned_events_merge_once_and_preserve_legacy_log_objects(self):
        original=event('whisper');extra=event('wavlm')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'a.json').write_text(json.dumps({'feature_events':[original,extra],'feature_event_log':{'schema':1}}))
            (root/'b.json').write_text(json.dumps({'calibration_feature_events':[extra],'calibration_feature_event_log':{'schema':1}}))
            (root/'summary.json').write_text(json.dumps({'feature_events':[{'event':extra}]}))
            merged,source=collect_embedded_events([original],root)
            self.assertEqual(merged,[original,extra]);self.assertEqual(source['deduplicated_embedded_events'],2)
            self.assertNotIn('source',original)
            self.assertEqual(source['owned_result_event_sources'][str(root/'a.json')][0]['merged_event_line'],2)
            (root/'c.json').write_text(json.dumps({'feature_events':[{'broken':True}],'feature_event_log':{'schema':1}}))
            with self.assertRaisesRegex(ValueError,'Malformed'):collect_embedded_events([original],root)


if __name__ == "__main__":
    unittest.main()
