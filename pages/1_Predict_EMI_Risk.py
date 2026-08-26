import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page Config
st.set_page_config(
    page_title="Predict EMI Risk - EMIPredict",
    page_icon="🔮",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .result-card-eligible {
        background-color: #064E3B;
        border: 2px solid #10B981;
        border-radius: 12px;
        padding: 24px;
        color: #ECFDF5;
        text-align: center;
        margin-bottom: 20px;
    }
    .result-card-highrisk {
        background-color: #78350F;
        border: 2px solid #F59E0B;
        border-radius: 12px;
        padding: 24px;
        color: #FEF3C7;
        text-align: center;
        margin-bottom: 20px;
    }
    .result-card-noteligible {
        background-color: #7F1D1D;
        border: 2px solid #EF4444;
        border-radius: 12px;
        padding: 24px;
        color: #FEF2F2;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-subcard {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔮 Real-Time EMI Risk & Safe EMI Capacity Engine")
st.caption("Input customer financial attributes to receive instant machine learning-driven eligibility classification and maximum safe monthly EMI capacity recommendation.")

# Helper function to load model artifacts safely
@st.cache_resource
def load_ml_artifacts():
    preprocessor_path = 'models/preprocessor.joblib'
    classifier_path = 'models/best_classifier.joblib'
    regressor_path = 'models/best_regressor.joblib'
    encoder_path = 'models/label_encoder.joblib'

    if not all(os.path.exists(p) for p in [preprocessor_path, classifier_path, regressor_path, encoder_path]):
        return None, None, None, None

    preprocessor = joblib.load(preprocessor_path)
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    label_encoder = joblib.load(encoder_path)
    return preprocessor, classifier, regressor, label_encoder

preprocessor, classifier, regressor, label_encoder = load_ml_artifacts()

if preprocessor is None:
    st.warning("⚠️ Machine Learning Models are currently training in the background. Please refresh in a moment once training finishes.")
    st.stop()

# Preset Selector for Quick Testing
st.markdown("### ⚡ Quick Test Profile Presets")
preset_col1, preset_col2, preset_col3 = st.columns(3)

preset_choice = st.radio(
    "Select a pre-filled applicant profile for instant evaluation:",
    ["Custom Input", "Low Risk / Safe Applicant", "Moderate / Marginal Applicant", "High Risk / Default Prone"],
    horizontal=True
)

# Preset Default Value Maps
defaults = {
    "age": 35, "gender": "Male", "marital_status": "Married", "education": "Graduate",
    "monthly_salary": 75000, "employment_type": "Private", "years_of_employment": 7, "company_type": "MNC",
    "house_type": "Own", "monthly_rent": 0, "family_size": 3, "dependents": 1,
    "school_fees": 5000, "college_fees": 0, "travel_expenses": 4000, "groceries_utilities": 12000, "other_monthly_expenses": 3000,
    "existing_loans": "No", "current_emi_amount": 0, "credit_score": 780, "bank_balance": 250000, "emergency_fund": 150000,
    "emi_scenario": "Vehicle EMI", "requested_amount": 400000, "requested_tenure": 36
}

if preset_choice == "Low Risk / Safe Applicant":
    defaults.update({
        "monthly_salary": 120000, "credit_score": 810, "bank_balance": 450000, "emergency_fund": 300000,
        "current_emi_amount": 0, "requested_amount": 300000, "requested_tenure": 24
    })
elif preset_choice == "Moderate / Marginal Applicant":
    defaults.update({
        "monthly_salary": 45000, "credit_score": 680, "bank_balance": 60000, "emergency_fund": 30000,
        "current_emi_amount": 8000, "requested_amount": 250000, "requested_tenure": 24
    })
elif preset_choice == "High Risk / Default Prone":
    defaults.update({
        "monthly_salary": 22000, "credit_score": 520, "bank_balance": 10000, "emergency_fund": 5000,
        "current_emi_amount": 12000, "monthly_rent": 8000, "groceries_utilities": 9000,
        "requested_amount": 500000, "requested_tenure": 36
    })

# Input Form Sections
with st.form("emi_prediction_form"):
    st.markdown("---")
    
    # Section A: Personal & Employment
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("👤 Personal Demographics")
        age = st.number_input("Age (Years)", min_value=18, max_value=80, value=int(defaults["age"]))
        gender = st.selectbox("Gender", ["Male", "Female"], index=0 if defaults["gender"]=="Male" else 1)
        marital_status = st.selectbox("Marital Status", ["Single", "Married"], index=0 if defaults["marital_status"]=="Single" else 1)
        education = st.selectbox("Education Level", ["High School", "Graduate", "Post Graduate", "Professional"], 
                                 index=["High School", "Graduate", "Post Graduate", "Professional"].index(defaults["education"]))

    with col2:
        st.subheader("💼 Employment & Income")
        monthly_salary = st.number_input("Monthly Gross Salary (INR ₹)", min_value=10000, max_value=1000000, value=int(defaults["monthly_salary"]), step=5000)
        employment_type = st.selectbox("Employment Type", ["Private", "Government", "Self-employed"], 
                                       index=["Private", "Government", "Self-employed"].index(defaults["employment_type"]))
        years_of_employment = st.number_input("Years of Work Experience", min_value=0, max_value=50, value=int(defaults["years_of_employment"]))
        company_type = st.selectbox("Company Category", ["Mid-size", "MNC", "Startup", "Large Indian", "Small"],
                                    index=["Mid-size", "MNC", "Startup", "Large Indian", "Small"].index(defaults["company_type"]))

    st.markdown("---")
    
    # Section B: Housing & Expenses
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("🏠 Housing & Household Profile")
        house_type = st.selectbox("Housing Ownership", ["Rented", "Family", "Own"], 
                                  index=["Rented", "Family", "Own"].index(defaults["house_type"]))
        monthly_rent = st.number_input("Monthly Rent Expense (INR ₹)", min_value=0, max_value=200000, value=int(defaults["monthly_rent"]), step=1000)
        family_size = st.number_input("Total Household Members", min_value=1, max_value=15, value=int(defaults["family_size"]))
        dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=int(defaults["dependents"]))

    with col4:
        st.subheader("💸 Monthly Financial Obligations")
        school_fees = st.number_input("School Fees (INR ₹)", min_value=0, max_value=100000, value=int(defaults["school_fees"]), step=1000)
        college_fees = st.number_input("College Fees (INR ₹)", min_value=0, max_value=150000, value=int(defaults["college_fees"]), step=1000)
        travel_expenses = st.number_input("Travel / Fuel Expenses (INR ₹)", min_value=0, max_value=100000, value=int(defaults["travel_expenses"]), step=500)
        groceries_utilities = st.number_input("Groceries & Utilities (INR ₹)", min_value=0, max_value=150000, value=int(defaults["groceries_utilities"]), step=1000)
        other_monthly_expenses = st.number_input("Other Expenses (INR ₹)", min_value=0, max_value=100000, value=int(defaults["other_monthly_expenses"]), step=500)

    st.markdown("---")
    
    # Section C: Financial Standing & Loan Request
    col5, col6 = st.columns(2)
    with col5:
        st.subheader("🏦 Banking & Credit Standing")
        existing_loans = st.selectbox("Existing Active Loans?", ["No", "Yes"], index=0 if defaults["existing_loans"]=="No" else 1)
        current_emi_amount = st.number_input("Current Existing EMI Burden (INR ₹)", min_value=0, max_value=200000, value=int(defaults["current_emi_amount"]), step=1000)
        credit_score = st.slider("Credit Worthiness Score (CIBIL)", min_value=300, max_value=850, value=int(defaults["credit_score"]))
        bank_balance = st.number_input("Current Bank Account Balance (INR ₹)", min_value=0, max_value=10000000, value=int(defaults["bank_balance"]), step=10000)
        emergency_fund = st.number_input("Available Emergency Savings (INR ₹)", min_value=0, max_value=5000000, value=int(defaults["emergency_fund"]), step=5000)

    with col6:
        st.subheader("📝 Loan Application Details")
        emi_scenario = st.selectbox("EMI Loan Category", [
            "E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI", "Personal Loan EMI", "Education EMI"
        ], index=["E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI", "Personal Loan EMI", "Education EMI"].index(defaults["emi_scenario"]))
        requested_amount = st.number_input("Desired Loan Principal (INR ₹)", min_value=5000, max_value=2000000, value=int(defaults["requested_amount"]), step=10000)
        requested_tenure = st.number_input("Repayment Tenure (Months)", min_value=3, max_value=84, value=int(defaults["requested_tenure"]), step=3)

    submit_button = st.form_submit_button("⚡ Assess Financial Risk & Predict Safe EMI", use_container_width=True)

if submit_button:
    # 1. Feature Engineering & Ratio Calculation
    total_expenses = monthly_rent + school_fees + college_fees + travel_expenses + groceries_utilities + other_monthly_expenses
    disposable_income = monthly_salary - total_expenses - current_emi_amount
    debt_to_income_ratio = current_emi_amount / max(monthly_salary, 1.0)
    expense_to_income_ratio = total_expenses / max(monthly_salary, 1.0)
    affordability_ratio = bank_balance / max(requested_amount, 1.0)
    emergency_fund_ratio = emergency_fund / max(monthly_salary, 1.0)

    # 2. Build Single-Row Input DataFrame
    input_data = pd.DataFrame([{
        'age': age, 'gender': gender, 'marital_status': marital_status, 'education': education,
        'monthly_salary': monthly_salary, 'employment_type': employment_type,
        'years_of_employment': years_of_employment, 'company_type': company_type,
        'house_type': house_type, 'monthly_rent': monthly_rent, 'family_size': family_size,
        'dependents': dependents, 'school_fees': school_fees, 'college_fees': college_fees,
        'travel_expenses': travel_expenses, 'groceries_utilities': groceries_utilities,
        'other_monthly_expenses': other_monthly_expenses, 'existing_loans': existing_loans,
        'current_emi_amount': current_emi_amount, 'credit_score': credit_score,
        'bank_balance': bank_balance, 'emergency_fund': emergency_fund,
        'emi_scenario': emi_scenario, 'requested_amount': requested_amount,
        'requested_tenure': requested_tenure,
        # Derived Ratios
        'total_expenses': total_expenses,
        'disposable_income': disposable_income,
        'debt_to_income_ratio': debt_to_income_ratio,
        'expense_to_income_ratio': expense_to_income_ratio,
        'affordability_ratio': affordability_ratio,
        'emergency_fund_ratio': emergency_fund_ratio
    }])

    # 3. Transform & Run Model Inference
    transformed_input = preprocessor.transform(input_data)
    
    cls_pred_encoded = classifier.predict(transformed_input)[0]
    cls_pred_class = label_encoder.inverse_transform([cls_pred_encoded])[0]
    
    cls_proba = classifier.predict_proba(transformed_input)[0] if hasattr(classifier, "predict_proba") else None
    
    reg_pred_emi = float(regressor.predict(transformed_input)[0])
    reg_pred_emi = max(500.0, min(50000.0, reg_pred_emi))  # Clip to domain bounds [500, 50000]

    requested_monthly_emi = requested_amount / requested_tenure

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📊 Underwriting Assessment & Prediction Results")

    # 4. Display Eligibility Class Card
    if cls_pred_class == "Eligible":
        st.markdown(f"""
        <div class="result-card-eligible">
            <h1 style="margin:0; font-size:2.4rem;">✅ ELIGIBLE (Low Risk)</h1>
            <p style="font-size:1.1rem; margin-top:8px;">Applicant possesses robust financial capacity, low debt burden, and strong credit standing.</p>
        </div>
        """, unsafe_allow_html=True)
    elif cls_pred_class == "High_Risk":
        st.markdown(f"""
        <div class="result-card-highrisk">
            <h1 style="margin:0; font-size:2.4rem;">⚠️ HIGH RISK (Marginal Case)</h1>
            <p style="font-size:1.1rem; margin-top:8px;">Applicant exhibits high expense ratios or limited buffer. Requires higher interest rate or collateral.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card-noteligible">
            <h1 style="margin:0; font-size:2.4rem;">❌ NOT ELIGIBLE (High Default Probability)</h1>
            <p style="font-size:1.1rem; margin-top:8px;">Loan application exceeds safe financial capacity. Rejection recommended.</p>
        </div>
        """, unsafe_allow_html=True)

    # 5. Display Key Financial & EMI Capacity Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-subcard">
            <div style="color:#94A3B8; font-size:0.85rem;">Recommended Safe Max EMI</div>
            <div style="color:#38BDF8; font-size:1.8rem; font-weight:bold;">₹{reg_pred_emi:,.2f}</div>
            <div style="font-size:0.8rem; color:#64748B;">Per Month</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        diff_emi = reg_pred_emi - requested_monthly_emi
        diff_color = "#10B981" if diff_emi >= 0 else "#EF4444"
        st.markdown(f"""
        <div class="metric-subcard">
            <div style="color:#94A3B8; font-size:0.85rem;">Requested Monthly EMI</div>
            <div style="color:{diff_color}; font-size:1.8rem; font-weight:bold;">₹{requested_monthly_emi:,.2f}</div>
            <div style="font-size:0.8rem; color:{diff_color};">{'Within Safety Limit' if diff_emi >= 0 else 'Exceeds Safety Cap'}</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-subcard">
            <div style="color:#94A3B8; font-size:0.85rem;">Monthly Disposable Income</div>
            <div style="color:#F59E0B; font-size:1.8rem; font-weight:bold;">₹{disposable_income:,.2f}</div>
            <div style="font-size:0.8rem; color:#64748B;">Salary - Expenses - EMIs</div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="metric-subcard">
            <div style="color:#94A3B8; font-size:0.85rem;">Debt-to-Income (DTI)</div>
            <div style="color:#818CF8; font-size:1.8rem; font-weight:bold;">{debt_to_income_ratio*100:.1f}%</div>
            <div style="font-size:0.8rem; color:#64748B;">Existing EMI Burden</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 6. Detailed Financial Health Breakdown Table
    st.subheader("📋 Financial Health Ratios & Underwriter Summary")
    
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.write("**Computed Financial Metrics:**")
        ratio_df = pd.DataFrame({
            "Financial Indicator": [
                "Total Monthly Expenses", "Disposable Surplus", "Debt-to-Income (DTI) Ratio",
                "Expense-to-Income Ratio", "Affordability Ratio (Balance / Principal)", "Emergency Savings Buffer"
            ],
            "Value": [
                f"₹{total_expenses:,.2f}", f"₹{disposable_income:,.2f}", f"{debt_to_income_ratio*100:.2f}%",
                f"{expense_to_income_ratio*100:.2f}%", f"{affordability_ratio:.2f}x", f"{emergency_fund_ratio:.1f} months salary"
            ]
        })
        st.dataframe(ratio_df, hide_index=True, use_container_width=True)

    with r_col2:
        st.write("**Model Classification Confidence:**")
        if cls_proba is not None:
            prob_df = pd.DataFrame({
                "Risk Class": label_encoder.classes_,
                "Probability Score": [f"{p*100:.2f}%" for p in cls_proba]
            })
            st.dataframe(prob_df, hide_index=True, use_container_width=True)
            
        st.markdown("**Underwriter Recommendation:**")
        if cls_pred_class == "Eligible":
            st.success("Approval recommended at standard prime interest rates. Requested loan amount is well within applicant's financial capacity.")
        elif cls_pred_class == "High_Risk":
            st.warning("Conditional approval recommended. Suggest extending tenure to reduce monthly EMI or requiring a co-applicant.")
        else:
            st.error("Rejection recommended. Disposable income or credit score is inadequate to support requested EMI commitment.")
