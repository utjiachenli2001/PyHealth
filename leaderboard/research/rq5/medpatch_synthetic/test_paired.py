"""Synthetic tests only. No external datasets or model downloads."""
import unittest

import numpy as np
from paired import _rank_table, compare, read_plan


class PairedTest(unittest.TestCase):
    def setUp(self):
        self.seeds = read_plan()["controls"]["seeds"]
        self.groups = [0, 0, 1, 2, 3, 4]
        self.y = [0, 0, 0, 1, 1, 1]
        self.port = [.1, .2, .3, .7, .8, .9]
        self.other = [.5] * 6
        self.runs = {s: (self.groups, self.y, self.port, self.other) for s in self.seeds}

    def test_perfect_vs_tied(self):
        report = compare(self.runs, 128)
        roc = report["metrics"]["roc_auc"]
        self.assertEqual(roc["port_minus_baseline"]["ci95"], [0.5, 0.5])
        self.assertAlmostEqual(roc["port_minus_paper"]["estimate"], 0.124)
        ap = report["metrics"]["pr_auc"]
        self.assertEqual(ap["port_minus_baseline"]["estimate"], .5)
        self.assertIsNone(ap["port_minus_paper"])
        self.assertGreater(report["skipped"], 0)
        self.assertEqual(report["valid_draws"] + report["skipped"], 128)

    def test_repeated_stays_and_partial_tie(self):
        # First patient sampled twice, giving six stays and nine positive-negative pairs.
        score = _rank_table(np.array([0,1,1,0]), np.array([.1,.9,.5,.5]), np.array([0,0,1,2]))
        # 2 perfect positives win 6 pairs. A third wins 2 and ties 1.
        np.testing.assert_allclose(score(np.array([2,1,1])), [8.5/9, (2+.75)/3])

    def test_stable_patient_ids_across_seeds(self):
        equal = {s: (self.groups, self.y, self.port, self.port) for s in self.seeds}
        for m in compare(equal, 64)["metrics"].values():
            self.assertEqual(m["port_minus_baseline"]["ci95"], [0., 0.])
        # Opposite model assignments on two seeds must cancel in every draw.
        equal[self.seeds[0]] = self.runs[self.seeds[0]]
        equal[self.seeds[1]] = (self.groups, self.y, self.other, self.port)
        for m in compare(equal, 64)["metrics"].values():
            np.testing.assert_allclose(m["port_minus_baseline"]["ci95"], 0, atol=1e-12)

    def test_incomplete_run(self):
        self.runs.pop(self.seeds[0])
        with self.assertRaises(ValueError):
            compare(self.runs, 32)


if __name__ == "__main__":
    unittest.main()
