"""Deterministic specialist review agents and optional LLM narration."""
from __future__ import annotations

import os
import requests


def run_specialist_agents(applicant: dict, score: dict) -> list[dict]:
    """Generate six transparent rule-based review perspectives."""
    income = applicant["monthly_income"]
    expenses = applicant["monthly_expenses"]
    debt = applicant["monthly_debt"]
    payment = applicant["on_time_payment_pct"]
    bills = applicant["recurring_bill_payment_pct"]
    stability = applicant["employment_stability_months"]
    savings = applicant["savings_balance"]
    utilization = applicant["credit_utilization_pct"]
    disposable = income - expenses - debt
    buffer_months = savings / max(expenses, 1)
    probability = score["repayment_probability"]

    payment_status = "Positive" if payment >= 85 and bills >= 85 else "Needs attention"
    income_status = "Positive" if stability >= 24 else "Needs attention"
    cash_status = "Positive" if disposable > 0 and buffer_months >= 2 else "Needs attention"
    ml_status = "Positive" if probability >= 0.70 else ("Review" if probability >= 0.45 else "Needs attention")

    return [
        {
            "agent": "Payment Behaviour Agent",
            "status": payment_status,
            "finding": f"On-time payment rate is {payment:.1f}% and recurring bill payment rate is {bills:.1f}%.",
            "signal": "Consistent payment history is a useful positive signal; gaps should be reviewed with context.",
        },
        {
            "agent": "Income & Stability Agent",
            "status": income_status,
            "finding": f"Reported income is {income:,.0f} per month with {stability:.0f} months of income-source stability.",
            "signal": "Longer income continuity can improve predictability, but does not guarantee future income.",
        },
        {
            "agent": "Cash Flow & Debt Agent",
            "status": cash_status,
            "finding": f"Estimated monthly surplus is {disposable:,.0f}; savings cover about {buffer_months:.1f} months of expenses.",
            "signal": "A positive monthly surplus and emergency savings can provide a buffer against shocks.",
        },
        {
            "agent": "ML Risk Agent",
            "status": ml_status,
            "finding": f"{score['model']} estimates a {probability:.1%} probability of repayment in this synthetic demo.",
            "signal": "This is a model estimate on simulated data, not a calibrated real-world credit probability.",
        },
        {
            "agent": "Fairness & Governance Agent",
            "status": "Review",
            "finding": f"Credit utilization is {utilization:.1f}%; the demo uses only the listed financial indicators.",
            "signal": "Do not infer protected traits. Review proxy effects, data quality, consent, explainability, and adverse-impact risk before any real use.",
        },
        {
            "agent": "Decision Summary Agent",
            "status": score["risk_band"],
            "finding": "The evidence is summarized for human review; no automated approval or rejection is made.",
            "signal": "Use additional verified context and human judgment. Applicants should be able to correct inaccurate data and seek review.",
        },
    ]


def optional_llm_summary(applicant: dict, score: dict, reviews: list[dict]) -> str | None:
    """Generate an optional narrative with Gemini or Groq; no key is required."""
    prompt = (
        "Write a concise, cautious explanation of this educational synthetic-data "
        "credit assessment. Do not recommend approving or rejecting a real person. "
        "Mention limitations and the need for human review.\n"
        f"Model score: {score}\nSpecialist findings: {reviews}"
    )

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": gemini_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]

    return None
