"""Unit tests for CreditWise AI's synthetic data and scoring workflow."""
import unittest

from core.agents import run_specialist_agents
from core.data import FEATURES, generate_synthetic_applicants, validate_applicant
from core.scoring import MODEL_NAMES, score_applicant, train_models


class CreditWiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_synthetic_applicants(400, random_state=7)
        cls.trained = train_models(cls.data, random_state=7)
        cls.applicant = {
            "monthly_income": 42000,
            "savings_balance": 90000,
            "monthly_expenses": 22000,
            "on_time_payment_pct": 92,
            "employment_stability_months": 30,
            "recurring_bill_payment_pct": 95,
            "monthly_debt": 6000,
            "credit_utilization_pct": 25,
        }

    def test_dataset_is_reproducible(self):
        first = generate_synthetic_applicants(120, random_state=10)
        second = generate_synthetic_applicants(120, random_state=10)
        self.assertTrue(first.equals(second))

    def test_dataset_has_expected_features_and_binary_target(self):
        self.assertTrue(set(FEATURES + ["repaid"]).issubset(self.data.columns))
        self.assertEqual(set(self.data["repaid"].unique()), {0, 1})

    def test_all_three_models_train_and_have_metrics(self):
        self.assertEqual(set(self.trained["models"]), set(MODEL_NAMES))
        for values in self.trained["metrics"].values():
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                self.assertGreaterEqual(values[metric], 0)
                self.assertLessEqual(values[metric], 1)

    def test_applicant_score_is_bounded(self):
        result = score_applicant(self.applicant, "Random Forest", self.trained)
        self.assertGreaterEqual(result["repayment_probability"], 0)
        self.assertLessEqual(result["repayment_probability"], 1)

    def test_invalid_percentages_are_rejected(self):
        bad = {**self.applicant, "on_time_payment_pct": 101}
        with self.assertRaises(ValueError):
            validate_applicant(bad)

    def test_all_six_specialist_reviews_are_returned(self):
        score = score_applicant(self.applicant, "Logistic Regression", self.trained)
        reviews = run_specialist_agents(self.applicant, score)
        self.assertEqual(len(reviews), 6)
        self.assertTrue(all(item["agent"] and item["finding"] for item in reviews))


if __name__ == "__main__":
    unittest.main()
