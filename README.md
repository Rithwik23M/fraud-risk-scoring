<<<<<<< HEAD
=======
# Fraud Risk Scoring & Alert Prioritisation Platform

> Independent portfolio project - simulated business environment using the PaySim synthetic dataset.

## Business Problem

A mobile payments fraud team receives more flagged transactions than analysts can manually review each day. Existing rule-based systems generate high volumes of low-quality alerts. This project builds a supervised machine learning model that scores each transaction by fraud risk and prioritises the analyst review queue concentrating effort on the highest-risk cases while quantifying the operational cost of false positives.

## Project Status

🚧 In progress

## Target Roles

- Fraud Risk Analyst
- Fraud Data Analyst
- Risk Data Analyst
- Financial Crime Analyst
- Data Analyst

## Skills Demonstrated

- Python (pandas, scikit-learn, SHAP, imbalanced-learn)
- SQL (SQLite - schema design, transformations, analytical queries)
- Machine learning (classification, class imbalance handling, model evaluation)
- Explainability (SHAP feature importance)
- Business Intelligence (Power BI dashboard)
- Git and GitHub (branching, pull requests, version control)
- Data quality testing (pytest)
- Documentation (architecture, data dictionary, methodology, model risk)

## Dataset

- **Source:** PaySim synthetic mobile money transaction dataset
- **Origin:** Kaggle - publicly available, no personal data
- **Licence:** Open for research and portfolio use
- **Size:** Approximately 6.3 million transactions
- **Fraud rate:** Under 0.2% - severe class imbalance handled deliberately

See `data/README.md` for full dataset documentation.

## Architecture
Full architecture diagram in `docs/architecture.md`.

## Repository Structure
## Quick Start

```bash
# Clone the repository
git clone git@github.com:Rithwik23M/fraud-risk-scoring.git
cd fraud-risk-scoring

# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # Git Bash on Windows
# source venv/bin/activate     # macOS or Linux

# Install dependencies
pip install -r requirements.txt

# Copy environment variable template
cp .env.example .env
```

See `docs/architecture.md` for full setup and run instructions.

## Documentation

- [Architecture](docs/architecture.md)
- [Data Dictionary](docs/data_dictionary.md)
- [Methodology](docs/methodology.md)
- [Model Risk and Limitations](docs/model_risk.md)
- [Interview Notes](docs/interview_notes.md)

## Limitations

- Built on synthetic data - not validated against real fraud patterns
- Not suitable for production use without independent review
- Model performance metrics apply to this dataset only
- Regulatory compliance has not been assessed

## Licence

MIT — see [LICENSE](LICENSE)
>>>>>>> 61eff3c5c276bf6f26b794f3c7a8b075b3ea6af8
