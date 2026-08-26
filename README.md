# EMIPredict: Intelligent Financial Risk Assessment Platform

An end-to-end, production-grade Data Science & Machine Learning platform featuring automated model tracking pipelines, dual classification and regression engines, and an interactive multi-page web application. Built to assess loan repayment risk and predict maximum safe monthly Equated Monthly Installment (EMI) capacity at scale using 400,000 financial records across 5 retail lending scenarios.

---

## System Architecture

![System Architecture](assets/architecture_diagram.png)

---

## Key Features

* **Dual Machine Learning Prediction Engine:** Real-time inferencing combining **Classification** (`Eligible`, `High_Risk`, `Not_Eligible`) and **Regression** (Maximum Safe Monthly EMI in ₹ INR).
* **Derived Financial Ratio Engineering:** Calculates Disposable Income, Debt-to-Income (DTI), Expense-to-Income, Affordability Ratio, and Emergency Fund Ratio from 22 raw applicant features.
* **MLflow MLOps Pipeline:** Local experiment tracking, hyperparameter logging, confusion matrix/residual artifact generation, and model registry (`EMI_Classification_Model` & `EMI_Regression_Model`).
* **Interactive Financial EDA:** Filterable visualizations analyzing distributions, credit score densities, and financial correlations across 5 lending scenarios.
* **Administrative Data Management (CRUD):** Full Create, Read, Update, and Delete interface allowing live manipulation and CSV export of applicant financial records.

---

## Tech Stack

* **Frontend & Dashboard:** Python, Streamlit, HTML5/CSS3 (Glassmorphism styling)
* **Machine Learning Engine:** Scikit-Learn, XGBoost, Pandas, NumPy
* **MLOps & Experiment Tracking:** MLflow, Joblib, SQLite
* **Data Visualization:** Seaborn, Matplotlib
* **Data Processing & Pipeline:** Custom Scikit-Learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`)

---

## Project Structure

```text
├── assets/                  # Architecture diagrams & visual assets
│   └── architecture_diagram.png
├── data/                    # Local dataset directory (data/*.csv excluded from Git tracking for data privacy)
├── models/                  # Preprocessor, label encoder, production model binaries & metrics
│   └── artifacts/           # Logged confusion matrices, residual plots, and feature importances
├── notebooks/               # Jupyter notebook for exploratory data analysis & pipeline testing
│   └── eda_and_pipeline.ipynb
├── pages/                   # Multi-page Streamlit application modules
│   ├── 1_Predict_EMI_Risk.py  # Real-time risk assessment & safe EMI capacity form
│   ├── 2_Data_Exploration.py # Interactive EDA dashboard & scenario visualizations
│   ├── 3_Model_Performance.py# MLflow experiment comparison & metric charts
│   └── 4_Data_Management.py  # Full administrative CRUD data interface
├── src/
│   ├── preprocessing.py     # Data cleaning, financial ratio engineering & stratified splitting
│   └── train_models.py       # MLflow model training, evaluation & registration pipeline
├── app.py                   # Main Streamlit landing page & executive dashboard
├── requirements.txt         # Project dependencies
└── README.md                # Production project documentation
```

---

## Getting Started (Local Setup)

### Prerequisites

* Python 3.10+
* Git

### Local Setup & Installation

1. **Clone the repository:**
```bash
git clone https://github.com/BATTI-CHANDAN-SINGH/fintech-emi-risk-assessment.git
cd fintech-emi-risk-assessment
```

2. **Set up virtual environment:**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Add Dataset (Local Only):**
Place your local dataset CSV inside the local `data/` folder named `emi_dataset.csv` (*Note: `data/*.csv` is ignored by Git for data privacy and compliance*).

5. **Run data preprocessing pipeline:**
```bash
python src/preprocessing.py
```

6. **Train ML models & register with MLflow:**
```bash
python src/train_models.py
```

7. **Launch Streamlit Application Locally:**
```bash
streamlit run app.py
```

* Streamlit Local Interface: `http://localhost:8501`

---

## MLOps Pipeline & Model Registry Workflow

1. **Data Preprocessing & Cleaning:** Standardizes mixed data types, imputes missing values, cleans categorical strings (`gender`), and engineers derived financial ratios.
2. **Model Training & Evaluation:** Fits Logistic Regression, Random Forest, and XGBoost models for both classification and regression targets.
3. **MLflow Tracking & Logging:** Logs accuracy, precision, recall, F1, ROC-AUC, RMSE, MAE, R², and MAPE along with confusion matrix and residual plot artifacts into `sqlite:///mlflow.db`.
4. **Model Selection & Registration:** Auto-selects top models and registers them in the MLflow Model Registry as `EMI_Classification_Model` and `EMI_Regression_Model`.

---

## Performance & Benchmarks

* **Classification Accuracy (Target >90%):** **`95.33% Accuracy`** (F1-Score: `0.9364`, ROC-AUC: `0.9962`) via XGBoost Classifier.
* **Regression RMSE (Target <₹2,000 INR):** **`₹852.12 INR RMSE`** (MAE: `₹351.83`, R² Score: `0.9879`) via XGBoost Regressor.
* **Inference Latency:** `< 20ms` real-time prediction turnaround time per applicant payload.

---

## License

Distributed under the MIT License. See `LICENSE` for details.
