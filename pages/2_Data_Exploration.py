import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocessing import load_dataset, clean_and_engineer_features

# Page Config
st.set_page_config(
    page_title="Data Exploration - EMIPredict",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Exploratory Data Analysis & Financial Risk Insights")
st.caption("Investigate financial distributions, risk factor relationships, and loan approval patterns across 400,000 applicant profiles and 5 lending scenarios.")

# Cache dataset loading
@st.cache_data
def get_clean_dataset():
    df = load_dataset()
    clean_df = clean_and_engineer_features(df)
    return clean_df

with st.spinner("Loading financial dataset..."):
    df = get_clean_dataset()

# Filter Sidebar Options
st.sidebar.header("🔍 Dataset Filters")

scenarios = ["All"] + list(df['emi_scenario'].unique())
selected_scenario = st.sidebar.selectbox("EMI Lending Scenario", scenarios)

emp_types = ["All"] + list(df['employment_type'].unique())
selected_emp = st.sidebar.selectbox("Employment Category", emp_types)

risk_levels = ["All"] + list(df['emi_eligibility'].unique())
selected_risk = st.sidebar.selectbox("Risk Eligibility Tier", risk_levels)

# Apply Filters
filtered_df = df.copy()
if selected_scenario != "All":
    filtered_df = filtered_df[filtered_df['emi_scenario'] == selected_scenario]
if selected_emp != "All":
    filtered_df = filtered_df[filtered_df['employment_type'] == selected_emp]
if selected_risk != "All":
    filtered_df = filtered_df[filtered_df['emi_eligibility'] == selected_risk]

# Metrics Row
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Filtered Records", f"{len(filtered_df):,}")
with m2:
    st.metric("Avg Monthly Salary", f"₹{filtered_df['monthly_salary'].mean():,.0f}")
with m3:
    st.metric("Avg Disposable Income", f"₹{filtered_df['disposable_income'].mean():,.0f}")
with m4:
    st.metric("Avg Credit Score", f"{filtered_df['credit_score'].mean():.0f}")

st.markdown("---")

# Chart Row 1: Scenario Breakdown & Eligibility Distribution
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Eligibility Distribution across Lending Scenarios")
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=filtered_df, x='emi_scenario', hue='emi_eligibility',
        palette={'Eligible': '#10B981', 'High_Risk': '#F59E0B', 'Not_Eligible': '#EF4444'},
        ax=ax1
    )
    plt.xticks(rotation=20, ha='right')
    ax1.set_title("Eligibility Count by Scenario")
    ax1.set_xlabel("EMI Category")
    ax1.set_ylabel("Applicant Count")
    st.pyplot(fig1)

with col2:
    st.subheader("2. Disposable Income Distribution by Risk Level")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sample_df = filtered_df.sample(n=min(5000, len(filtered_df)), random_state=42)
    sns.boxplot(
        data=sample_df, x='emi_eligibility', y='disposable_income',
        palette={'Eligible': '#10B981', 'High_Risk': '#F59E0B', 'Not_Eligible': '#EF4444'},
        ax=ax2
    )
    ax2.set_title("Disposable Income vs Risk Tier")
    ax2.set_xlabel("Risk Tier")
    ax2.set_ylabel("Disposable Income (INR ₹)")
    st.pyplot(fig2)

st.markdown("---")

# Chart Row 2: Credit Score Distribution & DTI vs Expense Ratio
col3, col4 = st.columns(2)

with col3:
    st.subheader("3. Credit Score Distribution across Eligibility Tiers")
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.kdeplot(
        data=sample_df, x='credit_score', hue='emi_eligibility',
        palette={'Eligible': '#10B981', 'High_Risk': '#F59E0B', 'Not_Eligible': '#EF4444'},
        common_norm=False, fill=True, alpha=0.3, ax=ax3
    )
    ax3.set_title("CIBIL Credit Score Density")
    ax3.set_xlabel("Credit Score (300 - 850)")
    st.pyplot(fig3)

with col4:
    st.subheader("4. Debt-to-Income vs Expense Ratio")
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=sample_df, x='debt_to_income_ratio', y='expense_to_income_ratio',
        hue='emi_eligibility',
        palette={'Eligible': '#10B981', 'High_Risk': '#F59E0B', 'Not_Eligible': '#EF4444'},
        alpha=0.6, ax=ax4
    )
    ax4.set_title("DTI Ratio vs Expense Ratio")
    ax4.set_xlabel("Debt-to-Income (DTI) Ratio")
    ax4.set_ylabel("Expense-to-Income Ratio")
    st.pyplot(fig4)

st.markdown("---")

# Chart Row 3: Correlation Heatmap of Financial Variables
st.subheader("5. Correlation Heatmap of Financial Variables")
num_cols = [
    'monthly_salary', 'disposable_income', 'total_expenses',
    'debt_to_income_ratio', 'expense_to_income_ratio',
    'credit_score', 'bank_balance', 'requested_amount', 'max_monthly_emi'
]

corr = sample_df[num_cols].corr()
fig5, ax5 = plt.subplots(figsize=(10, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax5)
ax5.set_title("Financial Feature Correlation Matrix")
st.pyplot(fig5)
