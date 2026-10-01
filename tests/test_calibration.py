"""Research controls: probability invariants and honest selective prediction."""
import unittest
import numpy as np
from ptdialect.calibration import apply_temperature, fit_temperature, choose_abstention_threshold


class TemperatureTests(unittest.TestCase):
    def test_identity_zero_support_and_argmax(self):
        p = np.array([[.8, .15, .05], [0, .3, .7], [.2, .2, .6]])
        np.testing.assert_allclose(apply_temperature(p, 1), p, atol=1e-14)
        for T in (.2, 2, 10):
            q = apply_temperature(p, T)
            np.testing.assert_allclose(q.sum(axis=1), 1)
            np.testing.assert_array_equal(q.argmax(axis=1), p.argmax(axis=1))
            self.assertEqual(q[1, 0], 0)
            self.assertTrue(np.all(q[0, :-1] > q[0, 1:]))

    def test_overconfidence_fit_softens_and_reduces_nll(self):
        p = np.tile([.99, .01], (10, 1))
        result = fit_temperature(p, np.array([0] * 8 + [1] * 2), [f"s{i}" for i in range(10)])
        self.assertGreater(result["T"], 1)
        self.assertLess(result["nll_after"], result["nll_before"])
        self.assertTrue(np.exp(-3) <= result["T"] <= np.exp(3))

    def test_underconfidence_fit_sharpens(self):
        p = np.tile([.55, .45], (8, 1))
        result = fit_temperature(p, np.zeros(8, dtype=int), [f"s{i}" for i in range(8)])
        self.assertLess(result["T"], 1)
        self.assertLess(result["nll_after"], result["nll_before"])

    def test_speaker_weights_ignore_repeat_clip_count(self):
        # Duplicating one speaker's entire observations must not alter the fit.
        p = np.array([[.99, .01], [.95, .05], [.6, .4]])
        y = np.array([0, 1, 0]); speakers = ["a", "b", "c"]
        base = fit_temperature(p, y, speakers)
        ids = [0, 0, 0, 1, 2]
        repeated = fit_temperature(p[ids], y[ids], [speakers[i] for i in ids])
        self.assertAlmostEqual(base["T"], repeated["T"], places=5)
        self.assertAlmostEqual(base["nll_after"], repeated["nll_after"], places=8)

    def test_invalid_probability_temperature_and_labels(self):
        for bad in ([], [[1]], [[.5, .4]], [[-.1, 1.1]], [[np.nan, .5]], [[np.inf, 0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                apply_temperature(bad, 1)
        for bad in (0, -1, np.nan, np.inf, None, True, "bad", [1]):
            with self.subTest(T=bad), self.assertRaises(ValueError):
                apply_temperature([[.5, .5]], bad)
        for labels, speakers in (([2], ["a"]), ([.5], ["a"]), ([0], []), ([0], [""]), ([0], [np.nan])):
            with self.subTest(labels=labels, speakers=speakers), self.assertRaises(ValueError):
                fit_temperature([[.5, .5]], labels, speakers)


class AbstentionTests(unittest.TestCase):
    def test_selects_maximum_feasible_coverage_and_keeps_ties(self):
        p = np.array([[.95, .05]] * 5 + [[.6, .4]] * 5)
        y = np.array([0] * 5 + [1] * 5)
        result = choose_abstention_threshold(p, y, [f"s{i}" for i in range(10)])
        self.assertEqual(result["threshold"], .95)
        self.assertEqual(result["accepted_speakers"], 5)
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["empirical_accuracy"], 1)

    def test_no_supported_solution_abstains_all(self):
        p = np.tile([.99, .01], (8, 1)); y = np.zeros(8, dtype=int)
        # Eight correct clips still provide only one independent speaker.
        result = choose_abstention_threshold(p, y, ["one"] * 8)
        self.assertFalse(result["feasible"])
        self.assertEqual(result["threshold"], 1.01)
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["empirical_accuracy"])

    def test_minimum_coverage_can_block_otherwise_good_tail(self):
        p = np.array([[.95, .05]] * 5 + [[.6, .4]] * 5)
        y = np.array([0] * 5 + [1] * 5)
        result = choose_abstention_threshold(p, y, [f"s{i}" for i in range(10)], min_coverage=.75)
        self.assertFalse(result["feasible"])

    def test_invalid_selection_controls(self):
        p, y, speakers = [[.8, .2]], [0], ["a"]
        for kwargs in ({"target_accuracy": 0}, {"target_accuracy": 1.1}, {"min_speakers": 0}, {"min_speakers": 4},
                       {"min_speakers": 1.5}, {"min_coverage": -.1}, {"min_coverage": 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                choose_abstention_threshold(p, y, speakers, **kwargs)


if __name__ == "__main__":
    unittest.main()
