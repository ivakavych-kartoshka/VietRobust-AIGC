"""Unit tests for VietRobust-AIGC core pipeline modules."""

from __future__ import annotations

import unicodedata
import unittest

from src.data.audit_and_split import (
    enrich_and_deduplicate,
    source_group_split,
    verify_no_group_leakage,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    calibrate_threshold_at_fpr,
    compute_auroc,
    evaluate_at_threshold,
    expected_calibration_error,
    mcnemar_test,
)
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)


class TestOrthographicTransforms(unittest.TestCase):
    SAMPLE = "Tôi không biết nhiều về nghiên cứu trí tuệ nhân tạo nhưng tôi rất thích học."

    def test_diacritic_drop_full(self) -> None:
        out = apply_orthographic_transform(self.SAMPLE, "diacritic_drop", intensity=1.0, seed=42)
        self.assertEqual(
            out,
            "Toi khong biet nhieu ve nghien cuu tri tue nhan tao nhung toi rat thich hoc.",
        )

    def test_reproducibility_with_seed(self) -> None:
        for name in ("diacritic_drop", "tone_noise", "unicode_nfd", "spacing_noise", "teencode"):
            a = apply_orthographic_transform(self.SAMPLE, name, intensity=0.5, seed=123)
            b = apply_orthographic_transform(self.SAMPLE, name, intensity=0.5, seed=123)
            self.assertEqual(a, b, f"Transform {name} was not deterministic")

    def test_unicode_nfd_and_canonicalize(self) -> None:
        nfd = apply_orthographic_transform(self.SAMPLE, "unicode_nfd", intensity=1.0, seed=42)
        self.assertTrue(unicodedata.is_normalized("NFD", nfd))
        self.assertNotEqual(nfd, self.SAMPLE)
        restored = canonicalize_vietnamese(nfd)
        self.assertTrue(unicodedata.is_normalized("NFC", restored))
        self.assertEqual(restored, self.SAMPLE)

    def test_teencode_applies(self) -> None:
        out = apply_orthographic_transform(self.SAMPLE, "teencode", intensity=1.0, seed=42)
        self.assertNotEqual(out, self.SAMPLE)
        self.assertNotIn("không", out)


class TestDatasetAuditAndSplit(unittest.TestCase):
    def test_dedup_and_no_leakage(self) -> None:
        records = []
        for g in range(20):
            records.append(
                {
                    "doc_id": f"h_{g}",
                    "source_group_id": f"grp_{g}",
                    "text": f"Bài viết số {g} do con người viết về chủ đề giáo dục đại học Việt Nam.",
                    "label": 0,
                }
            )
            records.append(
                {
                    "doc_id": f"a_{g}",
                    "source_group_id": f"grp_{g}",
                    "text": f"Bài viết số {g} do mô hình ngôn ngữ lớn sinh ra về giáo dục đại học.",
                    "label": 1,
                }
            )
        # Add exact duplicate
        records.append(dict(records[0], doc_id="dup_0"))

        kept, stats = enrich_and_deduplicate(records, min_syllables=5)
        self.assertEqual(stats["dropped_duplicate"], 1)
        self.assertEqual(len(kept), 40)

        split_records = source_group_split(kept, 0.6, 0.2, 0.2, seed=42)
        self.assertTrue(verify_no_group_leakage(split_records))


class TestEvaluationMetrics(unittest.TestCase):
    def test_auroc_fpr_calibration_and_ece(self) -> None:
        # 100 negatives (0.00..0.495) and 100 positives (0.50..0.995)
        y_true = [0] * 100 + [1] * 100
        y_score = [i * 0.005 for i in range(100)] + [0.5 + i * 0.005 for i in range(100)]

        self.assertAlmostEqual(compute_auroc(y_true, y_score), 1.0)
        tau = calibrate_threshold_at_fpr(y_true, y_score, target_fpr=0.01)
        res = evaluate_at_threshold(y_true, y_score, threshold=tau)
        self.assertLessEqual(res["fpr"], 0.01)
        self.assertEqual(res["tpr"], 1.0)

        ece = expected_calibration_error(y_true, y_score, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

        pt, lo, hi = bootstrap_ci(y_true, y_score, compute_auroc, n_resamples=100, seed=42)
        self.assertEqual(pt, 1.0)
        self.assertLessEqual(lo, pt)
        self.assertGreaterEqual(hi, pt)

    def test_mcnemar(self) -> None:
        y_true = [1] * 20
        pred_a = [1] * 18 + [0] * 2
        pred_b = [1] * 10 + [0] * 10
        res = mcnemar_test(y_true, pred_a, pred_b)
        self.assertEqual(res["b"], 8.0)
        self.assertEqual(res["c"], 0.0)
        self.assertLess(res["p_value"], 0.05)


if __name__ == "__main__":
    unittest.main()
