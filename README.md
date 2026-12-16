# CreditWise AI — Alternative Credit Intelligence

CreditWise AI is an educational alternative-credit assessment platform. It demonstrates how machine learning and explainable review workflows can help analyze applicants who may have limited traditional credit history.

It uses a reproducible **synthetic dataset** and does not connect to credit bureaus, banks, or real applicant records.

## What it includes

- Streamlit dashboard with Overview, Credit Assessment, Agentic Analysis, Data Explorer, Model Insights, and Applicant Dashboard views.
- Reproducible generator for 1,200 synthetic applicant records.
- Three classification models: Logistic Regression, Random Forest, and HistGradientBoosting.
- Stratified train/test evaluation with accuracy, precision, recall, F1, ROC-AUC, and confusion matrix.
- Applicant-level risk probability and model-based feature importance.
- Six deterministic specialist review agents covering payment behaviour, income stability, cash flow/debt, ML risk, fairness/governance, and decision summary.
- Optional LLM-generated explanation using Gemini or Groq environment variables.
- Unit tests for data generation, model training, scoring, validation, and agent output.

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/inshalashraf/CreditWise-AI.git
cd CreditWise-AI
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Applicant inputs

The demo uses these numerical indicators:

| Feature | Meaning |
|---|---|
| Monthly income | Estimated monthly income in currency units |
| Savings balance | Approximate savings available |
| Monthly expenses | Regular monthly living expenses |
| On-time payment % | Share of tracked payments made on time |
| Employment stability | Months in current employment or income arrangement |
| Recurring bill payment % | Share of recurring bills paid on time |
| Monthly debt | Estimated monthly debt obligations |
| Credit utilization % | Illustrative share of available revolving credit used |

The target is a simulated repayment outcome generated from a transparent probabilistic rule with noise. It is not a real default label and should not be interpreted as evidence of lending performance.

## Optional LLM explanation

The six specialist reviews are deterministic and work without an API key. To request an additional narrative summary, set one provider:

**Groq**
```bash
# Windows PowerShell
$env:GROQ_API_KEY="your-key"
$env:GROQ_MODEL="llama-3.3-70b-versatile"
```

**Gemini**
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-key"
$env:GEMINI_MODEL="gemini-2.0-flash"
```

Then restart Streamlit. Keep API keys private and never commit them to Git. If neither key is configured, the app uses its deterministic summary.

## Project structure

```text
CreditWise-AI/
├── app.py
├── core/
│   ├── __init__.py
│   ├── agents.py
│   ├── data.py
│   └── scoring.py
├── tests/
│   └── test_scoring.py
├── .gitignore
└── requirements.txt
```

## Responsible-use note

This is a portfolio and learning prototype, not a production credit-scoring product. It uses synthetic data, simplified assumptions, and uncalibrated model probabilities. It has not been validated for real underwriting, regulatory compliance, fairness, or consumer impact. Do not use it to approve, reject, price, or otherwise make decisions about real people. A real deployment would require lawful data sourcing, consent, security controls, representative validation, calibration, explainability, bias testing, human oversight, appeals, and legal/regulatory review.
