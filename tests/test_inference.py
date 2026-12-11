import unittest

from src.inference import (
    get_product_recommendations,
    load_artifacts,
    predict_customer_segment,
)


class TestShopperSpectrumInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = load_artifacts()

    def test_rfm_segmentation_profiles(self):
        cases = [
            (5, 18, 9000.0, "High-Value"),
            (60, 4, 1600.0, "Regular"),
            (15, 2, 450.0, "Occasional"),
            (220, 1, 250.0, "At-Risk"),
        ]
        for r, f, m, expected in cases:
            res = predict_customer_segment(
                r, f, m,
                self.artifacts["kmeans"],
                self.artifacts["scaler"],
                self.artifacts["cluster_labels"],
            )
            self.assertEqual(res["segment"], expected)

    def test_product_recommendations_exact_and_case_insensitive(self):
        res = get_product_recommendations(
            "  green vintage spot beaker ",
            self.artifacts["product_recs"],
            self.artifacts["upper_lookup"],
            top_n=5,
        )
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["matched_product"], "GREEN VINTAGE SPOT BEAKER")
        self.assertEqual(len(res["recommendations"]), 5)
        self.assertEqual(res["recommendations"][0]["product"], "BLUE VINTAGE SPOT BEAKER")

    def test_product_recommendations_suggestions_and_empty(self):
        empty_res = get_product_recommendations(
            "   ",
            self.artifacts["product_recs"],
            self.artifacts["upper_lookup"],
        )
        self.assertEqual(empty_res["status"], "empty")

        partial_res = get_product_recommendations(
            "VINTAGE SPOT BEAKER",
            self.artifacts["product_recs"],
            self.artifacts["upper_lookup"],
        )
        self.assertEqual(partial_res["status"], "not_found")
        self.assertTrue(any("GREEN VINTAGE SPOT BEAKER" in s for s in partial_res["suggestions"]))


if __name__ == "__main__":
    unittest.main()
