import unittest

from ptdialect.benchmark import DataError
from ptdialect.context_audit import training_sources


class TrainingSourceAudit(unittest.TestCase):
    def test_complete_crossed_cells_count_groups_without_identity_export(self):
        rows = [dict(dataset=s, label=label, speaker_id=f"{s}-{label}")
                for s in ("CV", "VF") for label in ("BR", "PT")]
        rows.append(dict(rows[0]))
        result = training_sources(rows, require_crossed=True)
        self.assertTrue(result["every_source_label_cell_present"])
        cv_br = next(r for r in result["cells"] if r["source"] == "CV" and r["label"] == "BR")
        self.assertEqual((cv_br["clips"], cv_br["speaker_groups"]), (2, 1))
        self.assertNotIn("speaker_id", str(result))

    def test_missing_cell_or_source_blocks_a_source_aware_comparison(self):
        rows = [dict(dataset="CV", label="BR", speaker_id="a"), dict(dataset="VF", label="PT", speaker_id="b")]
        with self.assertRaises(DataError):
            training_sources(rows, require_crossed=True)
        with self.assertRaises(DataError):
            training_sources([dict(label="BR", speaker_id="a")], require_crossed=True)
        self.assertEqual(training_sources(rows)["source_count"], 2)
        self.assertFalse(training_sources(rows)["every_source_label_cell_present"])


if __name__ == "__main__":
    unittest.main()
