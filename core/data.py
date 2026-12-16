"""Synthetic applicant data generation for the CreditWise AI demo."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "monthly_income",
    "savings_balance",
    "monthly_expenses",
    "on_time_payment_pct",
    "employment_stability_months",
    "recurring_bill_payment_pct",
    "monthly_debt",
    "credit_utilization_pct",
]

FEATURE_LABELS = {
    "monthly_income": "Monthly income",
    "savings_balance": "Savings balance",
    "monthly_expenses": "Monthly expenses",
    "on_time_payment_pct": "On-time payment rate",
    "employment_stability_months": "Income stability (months)",
    "recurring_bill_payment_pct": "Recurring bill payment rate",
    "monthly_debt": "Monthly debt",
    "credit_utilization_pct": "Credit utilization",
}


def generate_synthetic_applicants(
    n_samples: int = 1200, random_state: int = 42
) -> pd.DataFrame:
    """Create a reproducible, entirely synthetic applicant dataset.

    The simulated target is generated from a simple risk formula plus noise.
    It is intended only for demonstrating a machine-learning workflow.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 100:
        raise ValueError("n_samples must be an integer of at least 100")

    rng = np.random.default_rng(random_state)
    income = np.clip(rng.lognormal(10.65, 0.48, n_samples), 900, 180000)
    savings = np.clip(income * rng.lognormal(0.45, 0.95, n_samples), 0, 900000)
    expense_ratio = np.clip(rng.normal(0.57, 0.16, n_samples), 0.18, 1.15)
    expenses = income * expense_ratio
    payment_rate = np.clip(rng.beta(8.5, 2.0, n_samples) * 100, 15, 100)
    stability = np.clip(rng.gamma(2.8, 16, n_samples), 0, 240)
    bill_rate = np.clip(rng.beta(8.0, 2.3, n_samples) * 100, 10, 100)
    debt_ratio = np.clip(rng.lognormal(-1.05, 0.85, n_samples), 0.01, 1.8)
    debt = income * debt_ratio
    utilization = np.clip(rng.beta(2.1, 3.8, n_samples) * 100, 0, 100)

    disposable_ratio = (income - expenses - debt) / np.maximum(income, 1)
    savings_buffer = savings / np.maximum(expenses, 1)

    # Positive values indicate stronger simulated repayment capacity.
    latent_score = (
        0.034 * (payment_rate - 70)
        + 0.025 * (bill_rate - 70)
        + 0.018 * (np.minimum(stability, 120) - 36)
        + 1.15 * np.clip(disposable_ratio, -1, 0.65)
        + 0.22 * np.log1p(np.minimum(savings_buffer, 18))
        - 0.012 * (utilization - 45)
        + rng.normal(0, 0.9, n_samples)
    )
    repayment_probability = 1 / (1 + np.exp(-latent_score))
    repaid = rng.binomial(1, repayment_probability)

    return pd.DataFrame(
        {
            "monthly_income": np.round(income, 2),
            "savings_balance": np.round(savings, 2),
            "monthly_expenses": np.round(expenses, 2),
            "on_time_payment_pct": np.round(payment_rate, 2),
            "employment_stability_months": np.round(stability, 1),
            "recurring_bill_payment_pct": np.round(bill_rate, 2),
            "monthly_debt": np.round(debt, 2),
            "credit_utilization_pct": np.round(utilization, 2),
            "repaid": repaid.astype(int),
        }
    )


def validate_applicant(values: dict) -> dict[str, float]:
    """Validate and normalize a single applicant's feature dictionary."""
    if not isinstance(values, dict):
        raise ValueError("Applicant input must be a dictionary")

    normalized: dict[str, float] = {}
    for feature in FEATURES:
        if feature not in values:
            raise ValueError(f"Missing required feature: {feature}")
        value = values[feature]
        if isinstance(value, bool):
            raise ValueError(f"{feature} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{feature} must be numeric") from exc
        if not np.isfinite(number):
            raise ValueError(f"{feature} must be finite")
        if number < 0:
            raise ValueError(f"{feature} cannot be negative")
        normalized[feature] = number

    for feature in ("on_time_payment_pct", "recurring_bill_payment_pct", "credit_utilization_pct"):
        if normalized[feature] > 100:
            raise ValueError(f"{feature} must be between 0 and 100")
    if normalized["monthly_income"] <= 0:
        raise ValueError("monthly_income must be greater than zero")
    return normalized
