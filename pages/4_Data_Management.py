import streamlit as st
import pandas as pd
import numpy as np
import os
from src.preprocessing import load_dataset, clean_and_engineer_features

# Page Config
st.set_page_config(
    page_title="Data Management - EMIPredict",
    page_icon="🗄️",
    layout="wide"
)

DATA_PATH = "data/emi_dataset.csv"

st.title("🗄️ Administrative Financial Data Management (CRUD)")
st.caption("Perform Create, Read, Update, and Delete operations on the applicant database.")

# Helper to load raw dataset
def get_raw_df():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH, low_memory=False)
    else:
        return load_dataset()

# Helper to save raw dataset
def save_df(df_to_save):
    df_to_save.to_csv(DATA_PATH, index=False)
    st.cache_data.clear()

df_raw = get_raw_df()

# 4 Main Action Tabs
tab_read, tab_create, tab_update, tab_delete = st.tabs([
    "📖 Read / View Data", "➕ Create New Profile", "✏️ Update Profile", "❌ Delete Profile"
])

# -------------------------------------------------------------
# TAB 1: READ / BROWSE DATASET
# -------------------------------------------------------------
with tab_read:
    st.subheader("📖 Applicant Dataset Explorer")
    
    r_col1, r_col2, r_col3 = st.columns(3)
    with r_col1:
        search_scenario = st.selectbox("Filter by EMI Scenario", ["All"] + list(df_raw['emi_scenario'].dropna().unique()))
    with r_col2:
        search_eligibility = st.selectbox("Filter by Risk Eligibility", ["All"] + list(df_raw['emi_eligibility'].dropna().unique()))
    with r_col3:
        rows_per_page = st.slider("Rows to Display", min_value=10, max_value=200, value=25)

    display_df = df_raw.copy()
    if search_scenario != "All":
        display_df = display_df[display_df['emi_scenario'] == search_scenario]
    if search_eligibility != "All":
        display_df = display_df[display_df['emi_eligibility'] == search_eligibility]

    st.markdown(f"**Showing {len(display_df):,} matching profiles (Total in DB: {len(df_raw):,})**")
    st.dataframe(display_df.head(rows_per_page), use_container_width=True)

    csv_data = display_df.head(1000).to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv_data,
        file_name="filtered_emi_applicants.csv",
        mime="text/csv"
    )

# -------------------------------------------------------------
# TAB 2: CREATE NEW APPLICANT PROFILE
# -------------------------------------------------------------
with tab_create:
    st.subheader("➕ Create & Append New Applicant Record")
    with st.form("create_applicant_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            c_age = st.number_input("Age", 18, 80, 30)
            c_gender = st.selectbox("Gender", ["Male", "Female"])
            c_marital = st.selectbox("Marital Status", ["Single", "Married"])
            c_edu = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])
            c_salary = st.number_input("Monthly Salary (₹)", 10000, 1000000, 60000)
            c_emp = st.selectbox("Employment Type", ["Private", "Government", "Self-employed"])
            c_exp = st.number_input("Experience (Years)", 0, 40, 5)

        with c2:
            c_company = st.selectbox("Company Type", ["Mid-size", "MNC", "Startup", "Large Indian", "Small"])
            c_house = st.selectbox("House Ownership", ["Rented", "Family", "Own"])
            c_rent = st.number_input("Monthly Rent (₹)", 0, 100000, 10000)
            c_family = st.number_input("Family Size", 1, 15, 3)
            c_dep = st.number_input("Dependents", 0, 10, 1)
            c_school = st.number_input("School Fees (₹)", 0, 50000, 2000)
            c_college = st.number_input("College Fees (₹)", 0, 100000, 0)

        with c3:
            c_travel = st.number_input("Travel Expenses (₹)", 0, 50000, 3000)
            c_groc = st.number_input("Groceries & Utilities (₹)", 0, 100000, 8000)
            c_other = st.number_input("Other Expenses (₹)", 0, 50000, 2000)
            c_loans = st.selectbox("Existing Loans", ["No", "Yes"])
            c_emi_cur = st.number_input("Current EMI (₹)", 0, 100000, 0)
            c_cibil = st.slider("Credit Score", 300, 850, 750)
            c_bank = st.number_input("Bank Balance (₹)", 0, 5000000, 150000)
            c_emerg = st.number_input("Emergency Fund (₹)", 0, 2000000, 80000)
            c_scenario = st.selectbox("EMI Scenario", ["E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI", "Personal Loan EMI", "Education EMI"])
            c_req_amt = st.number_input("Requested Principal (₹)", 10000, 2000000, 200000)
            c_req_ten = st.number_input("Requested Tenure (Months)", 3, 84, 24)
            c_eligibility = st.selectbox("Assigned Risk Class", ["Eligible", "High_Risk", "Not_Eligible"])
            c_max_emi = st.number_input("Max Monthly EMI (₹)", 500, 50000, 8000)

        create_btn = st.form_submit_button("➕ Append Record to Database", use_container_width=True)

    if create_btn:
        new_row = {
            'age': c_age, 'gender': c_gender, 'marital_status': c_marital, 'education': c_edu,
            'monthly_salary': c_salary, 'employment_type': c_emp, 'years_of_employment': c_exp,
            'company_type': c_company, 'house_type': c_house, 'monthly_rent': c_rent,
            'family_size': c_family, 'dependents': c_dep, 'school_fees': c_school,
            'college_fees': c_college, 'travel_expenses': c_travel, 'groceries_utilities': c_groc,
            'other_monthly_expenses': c_other, 'existing_loans': c_loans,
            'current_emi_amount': c_emi_cur, 'credit_score': c_cibil, 'bank_balance': c_bank,
            'emergency_fund': c_emerg, 'emi_scenario': c_scenario, 'requested_amount': c_req_amt,
            'requested_tenure': c_req_ten, 'emi_eligibility': c_eligibility, 'max_monthly_emi': c_max_emi
        }
        df_updated = pd.concat([df_raw, pd.DataFrame([new_row])], ignore_index=True)
        save_df(df_updated)
        st.success(f"✅ Record successfully created! New dataset total rows: {len(df_updated):,}")

# -------------------------------------------------------------
# TAB 3: UPDATE EXISTING APPLICANT PROFILE
# -------------------------------------------------------------
with tab_update:
    st.subheader("✏️ Update Applicant Profile Attributes")
    row_idx = st.number_input("Enter Applicant Row Index to Edit", min_value=0, max_value=len(df_raw)-1, value=0)
    
    selected_row = df_raw.iloc[row_idx]
    st.info(f"Loaded Profile Index {row_idx}: {selected_row.get('gender', 'N/A')}, Age {selected_row.get('age', 'N/A')}, Salary ₹{selected_row.get('monthly_salary', 'N/A')}")

    with st.form("update_applicant_form"):
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            u_salary = st.number_input("Update Monthly Salary (₹)", value=float(selected_row['monthly_salary']) if pd.notnull(selected_row['monthly_salary']) else 50000.0)
            u_cibil = st.number_input("Update Credit Score", min_value=300, max_value=850, value=int(selected_row['credit_score']) if pd.notnull(selected_row['credit_score']) else 700)
            u_bank = st.number_input("Update Bank Balance (₹)", value=float(selected_row['bank_balance']) if pd.notnull(selected_row['bank_balance']) else 100000.0)
        with u_col2:
            u_rent = st.number_input("Update Monthly Rent (₹)", value=float(selected_row['monthly_rent']) if pd.notnull(selected_row['monthly_rent']) else 0.0)
            u_emi_cur = st.number_input("Update Current EMI Burden (₹)", value=float(selected_row['current_emi_amount']) if pd.notnull(selected_row['current_emi_amount']) else 0.0)
            u_eligibility = st.selectbox("Update Eligibility Tier", ["Eligible", "High_Risk", "Not_Eligible"], 
                                         index=["Eligible", "High_Risk", "Not_Eligible"].index(selected_row['emi_eligibility']) if selected_row['emi_eligibility'] in ["Eligible", "High_Risk", "Not_Eligible"] else 0)

        update_btn = st.form_submit_button("✏️ Save Updated Profile Attributes", use_container_width=True)

    if update_btn:
        df_raw.at[row_idx, 'monthly_salary'] = u_salary
        df_raw.at[row_idx, 'credit_score'] = u_cibil
        df_raw.at[row_idx, 'bank_balance'] = u_bank
        df_raw.at[row_idx, 'monthly_rent'] = u_rent
        df_raw.at[row_idx, 'current_emi_amount'] = u_emi_cur
        df_raw.at[row_idx, 'emi_eligibility'] = u_eligibility
        
        save_df(df_raw)
        st.success(f"✅ Record at Index {row_idx} successfully updated!")

# -------------------------------------------------------------
# TAB 4: DELETE APPLICANT PROFILE
# -------------------------------------------------------------
with tab_delete:
    st.subheader("❌ Delete Applicant Profile Record")
    del_idx = st.number_input("Enter Applicant Row Index to Delete", min_value=0, max_value=len(df_raw)-1, value=0, key="del_idx_input")
    
    record_to_del = df_raw.iloc[del_idx]
    st.warning(f"⚠️ You are about to delete Index {del_idx}: {record_to_del.get('gender', '')}, Age {record_to_del.get('age', '')}, Salary ₹{record_to_del.get('monthly_salary', '')}, Scenario: {record_to_del.get('emi_scenario', '')}")
    
    confirm_del = st.checkbox("Confirm permanent deletion of this record")
    if st.button("❌ Delete Record from Database", disabled=not confirm_del):
        df_new = df_raw.drop(index=del_idx).reset_index(drop=True)
        save_df(df_new)
        st.success(f"✅ Record {del_idx} permanently deleted! Remaining records: {len(df_new):,}")
