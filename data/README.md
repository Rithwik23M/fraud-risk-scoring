# Data

## Dataset: PaySim Synthetic Mobile Money Transactions

### Source
- **Name:** PaySim — Synthetic Financial Dataset for Fraud Detection
- **Origin:** Kaggle
- **URL:** https://www.kaggle.com/datasets/ealaxi/paysim1
- **Licence:** Open for research and portfolio use

### Description
PaySim simulates mobile money transactions based on a sample of real transactions
extracted from one month of financial logs from a mobile money service in Africa.
Fraudulent behaviour has been injected synthetically to enable fraud detection research.

### Why This Dataset
- No real personal data — safe for public portfolio use
- Realistic transaction typologies including CASH_OUT and TRANSFER fraud patterns
- Severe class imbalance (under 0.2% fraud) — mirrors real-world conditions
- Widely used in fraud analytics research — results are comparable and explainable

### Download Instructions
1. Create a free Kaggle account at kaggle.com
2. Go to https://www.kaggle.com/datasets/ealaxi/paysim1
3. Click Download
4. Extract the CSV file
5. Place it in data/raw/
6. The filename will be: PS_20174392719_1491204439457_log.csv

### Important
- The raw data file is gitignored and must never be committed to the repository
- The file is approximately 470 MB
- Do not share or redistribute the raw file

### Schema

| Column | Type | Description |
|---|---|---|
| step | int | Time step — 1 step equals 1 hour |
| type | str | Transaction type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| amount | float | Transaction amount in local currency |
| nameOrig | str | Customer initiating the transaction |
| oldbalanceOrg | float | Sender balance before transaction |
| newbalanceOrig | float | Sender balance after transaction |
| nameDest | str | Recipient of the transaction |
| oldbalanceDest | float | Recipient balance before transaction |
| newbalanceDest | float | Recipient balance after transaction |
| isFraud | int | Target label — 1 if fraudulent, 0 if legitimate |
| isFlaggedFraud | int | Rule-based flag for transfers over 200,000 |
