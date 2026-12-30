# Employee Promotion Probability Predictor

An interactive HR analytics web application built with **Python**, **Streamlit**, and **scikit-learn**. It predicts the probability of an employee being promoted based on performance, training, tenure, and recognition metrics—complete with actionable recommendations, batch CSV scoring, and model evaluation visuals.

## Features

- **Single Employee Predictor:** Enter an individual employee's profile to get an instant promotion probability score, decision status, and personalized improvement tips.
- **Batch CSV Scoring:** Upload a CSV of multiple employees to rank promotion readiness across teams and download the scored results.
- **Switchable ML Models:** Toggle between **Random Forest** and **Logistic Regression** pipelines directly from the sidebar, and adjust the promotion decision threshold.
- **Model & Data Insights:** Inspect Accuracy, F1-Score, ROC-AUC, the ROC Curve, and top feature drivers interactively.
- **Ready-to-Run Dataset:** Includes a pre-generated synthetic dataset (`data/employees.csv`) plus `generate_data.py` to regenerate fresh data anytime.

## Tech Stack

- **UI Framework:** Streamlit
- **Data Processing:** pandas, NumPy
- **Machine Learning:** scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`, `LogisticRegression`)
- **Visualization:** Matplotlib

## Project Structure

```text
Employee-Promotion-Probability-Predictor/
├── app.py                  # Main Streamlit web application
├── generate_data.py        # Synthetic HR dataset generator script
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── data/
    └── employees.csv       # Pre-generated sample dataset (1,200 rows)
```

## Setup & Run Locally

1. **Extract the project folder** and open a terminal inside it:
   ```bash
   cd Employee-Promotion-Probability-Predictor
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```

The application will open automatically in your browser at `http://localhost:8501`.

*(Optional)* To regenerate the synthetic dataset:
```bash
python generate_data.py
```
