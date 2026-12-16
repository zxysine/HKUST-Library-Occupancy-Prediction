"""Data-free tests for replay, midnight gating and final scoring boundaries."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from final_test import evaluate, synthetic
from forecast_dates import at_issue, duration_probs, occupancy, validate_gate
from replay import compare_frame, stage_sequence


class ReleaseChecks(unittest.TestCase):
    def test_an_issue_sees_only_available_completed_gate(self):
        issue = pd.Timestamp("2026-12-01")
        gate = validate_gate(pd.DataFrame({
            "bucket_hkt": ["2026-11-30 22:00", "2026-11-30 22:00", "2026-11-30 23:00", "2026-12-01 00:00"],
            "available_hkt": ["2026-11-30 23:00", "2026-12-01 02:00", "2026-12-01 00:15", "2026-12-01 01:00"],
            "entries": [12, 90, 19, 500],
        }), pd.Timestamp("2026-11-16 23:00"))
        self.assertEqual(at_issue(gate, issue).tolist(), [12])

    def test_bucket_recurrence_precedes_target(self):
        h = pd.date_range("2026-11-27 23:00", periods=2, freq="h")
        calendar = pd.DataFrame(index=h)
        probabilities = duration_probs("D4", np.r_[[.25]*6, [.75]*6], calendar)
        np.testing.assert_equal(probabilities, [.25, .75])
        self.assertEqual(occupancy([20, 11], probabilities), 16.0)

    def test_synthetic_summary_and_lock(self):
        obs, pred, info = synthetic()
        _, _, _, scores = evaluate(obs, pred, info, lambda t, n, s, f: np.repeat(n/5., 5))
        a = next(x for x in scores if x["task"]=="end_to_end_floor" and x["floor"]=="MEAN_OVER_FLOORS")
        self.assertEqual(a["mae"], 4.0)
        missing = ROOT / "must_not_be_opened.csv"
        r = subprocess.run([sys.executable, str(ROOT/"scripts/final_test.py"), "--observations", str(missing)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Final test is locked", r.stderr)
        self.assertNotIn("No such file", r.stderr)

    def test_late_forecast_input_is_rejected(self):
        obs, pred, info = synthetic()
        pred.loc[0, "latest_allowed_gate_hkt"] = "2026-12-01 00:01"
        with self.assertRaisesRegex(ValueError, "midnight"):
            evaluate(obs, pred, info, lambda *_: np.zeros(5))

    def test_prior_diagnostic_stays_separate(self):
        obs, pred, info = synthetic()
        obs.loc[0, "prior_diagnostic"] = True
        _, _, _, scores = evaluate(obs, pred, info, lambda t, n, s, f: np.repeat(n/5., 5))
        self.assertEqual({x["analysis_group"] for x in scores}, {"prior_diagnostic_supplement"})

    def test_replay_path_and_mismatch(self):
        self.assertEqual(stage_sequence("round3"), ["round1", "round2", "round3"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"p.csv"
            q = Path(d)/"q.csv"
            p.write_text("x,y\n0.000005,a\n")
            q.write_text("x,y\n0.00000501,a\n")
            self.assertTrue(compare_frame(p, q)["ok"])
            q.write_text("x,y\n0.000015,a\n")
            self.assertFalse(compare_frame(p, q)["ok"])


if __name__ == "__main__":
    unittest.main()
