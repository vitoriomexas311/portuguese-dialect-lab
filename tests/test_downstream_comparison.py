"""Paired downstream uncertainty must use equal cohorts and independent clusters."""
import unittest

from ptdialect.downstream_comparison import align, compare


def rows():
    return [dict(id=str(i), speaker_id=f"s{i//2}", label="PT" if i < 2 else "BR",
                 task="transcribe", reference_pt="olá mundo", prediction="olá mundo",
                 reference_en="hello world", translation="hello world", english_provenance="human corpus fixture")
            for i in range(4)]


class DownstreamComparisonTests(unittest.TestCase):
    def test_identical_predictions_have_exactly_zero_paired_interval(self):
        result = compare(rows(), list(reversed(rows())), resamples=20)
        for metric in result["metrics"].values():
            self.assertEqual((metric["a_minus_b"], metric["low"], metric["high"]), (0, 0, 0))

    def test_wer_direction_and_missing_translation_are_explicit(self):
        a, b = rows(), rows()
        for row in b:
            row["prediction"] = ""
        for row in a + b:
            del row["translation"]
        result = compare(a, b, resamples=20)
        self.assertEqual(set(result["metrics"]), {"speaker_label_macro_wer"})
        metric = result["metrics"]["speaker_label_macro_wer"]
        self.assertEqual(metric["a_minus_b"], -1)
        self.assertEqual(metric["improvement_direction"], "negative")

    def test_reference_or_cohort_changes_cannot_be_paired(self):
        a, b = rows(), rows()
        b[0]["reference_en"] = "different reference"
        with self.assertRaises(ValueError):
            align(a, b)
        with self.assertRaises(ValueError):
            align(a, rows()[:-1])
        with self.assertRaises(ValueError):
            align(a, rows() + [rows()[0]])

    def test_direct_st_compares_english_without_portuguese_wer(self):
        a, b = rows(), rows()
        for row in b:
            row["task"] = "translate"
            row["prediction"] = row["translation"]
        result = compare(a, b, resamples=10)
        self.assertEqual(set(result["metrics"]), {"chrf_plus_plus", "sacrebleu"})


if __name__ == "__main__":
    unittest.main()
