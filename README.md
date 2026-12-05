# Loan Approval Prediction

A beginner classification project that predicts a loan approval outcome from applicant information.

## Project structure
```text
Loan-Approval-Prediction/
├── data/
│   └── sample_data.csv
├── models/                 # Created after training
├── src/
│   └── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements
- Python 3.9 or later
- pandas
- scikit-learn
- joblib

## Setup and run
1. Open a terminal inside this project folder.
2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   ```
3. Activate it:
   - Windows: `venv\\Scripts\\activate`
   - macOS/Linux: `source venv/bin/activate`
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Train the model:
   ```bash
   python src/train.py
   ```

The script prints evaluation metrics and saves the trained model in `models/model.joblib`.

## Dataset
`data/sample_data.csv` is a small, illustrative sample dataset created for learning and testing the code. It is **not** a real-world or production dataset. Replace it with a larger, properly sourced dataset before drawing conclusions.

## Notes
- This is an educational baseline using a Random Forest model.
- The test split is small, so evaluation scores can vary and should not be treated as reliable performance claims.
- Do not use predictions from this demo for real financial, hiring, lending, or public-health decisions.
