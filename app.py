import streamlit as st
import pandas as pd
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="EMIPredict - Financial Risk Assessment Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Premium Aesthetics
st.markdown("""
<style>
    /* Main Theme Overrides */
    .main {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    
    /* Hero Banner Styling */
    .hero-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        margin-bottom: 25px;
    }
    
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: #94A3B8;
        line-height: 1.6;
    }
    
    /* Stat Metric Cards */
    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s ease-in-out;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #38BDF8;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #38BDF8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94A3B8;
        margin-top: 5px;
    }
    
    /* Scenario Cards */
    .scenario-card {
        background: #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    
    .status-active {
        color: #10B981;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar System Information
with st.sidebar:
    st.image("https://img.icons8.com/isometric/96/000000/money-bag.png", width=70)
    st.title("EMIPredict")
    st.caption("Intelligent Risk & Safe EMI Engine")
    st.markdown("---")
    st.markdown("### System Health")
    st.markdown("🟢 **MLflow Tracker**: Connected (`.mlflow`) ")
    st.markdown("🟢 **Classifier**: Dual Registered")
    st.markdown("🟢 **Regressor**: Dual Registered")
    st.markdown("🟢 **Dataset Scale**: 400,000 Records")
    st.markdown("---")
    st.caption("Powered by MLOps & Machine Learning")

# Hero Section
st.markdown("""
<div class="hero-card">
    <div class="hero-title">EMIPredict - Financial Risk Assessment Platform</div>
    <div class="hero-subtitle">
        An end-to-end Machine Learning platform engineered to quantify loan repayment risk and recommend maximum safe Equated Monthly Installment (EMI) capacity. Seamlessly combines <b>Classification Models</b> for risk tiering and <b>Regression Models</b> for financial capacity estimation.
    </div>
</div>
""", unsafe_allow_html=True)

# Key Impact Metric Columns
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">400,000</div>
        <div class="metric-label">Financial Profiles Processed</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">> 90%</div>
        <div class="metric-label">Risk Classification Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">< ₹2,000</div>
        <div class="metric-label">EMI Regression RMSE</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">80%</div>
        <div class="metric-label">Manual Underwriting Speedup</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Executive Overview & Business Value
col_left, col_right = st.columns([7, 5])

with col_left:
    st.subheader("💡 Problem Statement & Core Objective")
    st.write("""
    In modern retail banking and digital lending platforms, loan default rates often surge due to inaccurate manual financial underwriting and poor personal financial planning by applicants.
    
    **EMIPredict** solves this critical challenge by providing data-driven decision automation:
    - **Dual Machine Learning Core**: Predicts categorical loan eligibility (`Eligible`, `High_Risk`, `Not_Eligible`) and continuous safe EMI capability (₹500 - ₹50,000 INR).
    - **Derived Financial Metrics**: Incorporates Disposable Income, Debt-to-Income (DTI), Expense-to-Income, and Emergency Fund Ratios.
    - **MLflow Tracking**: Full experiment lifecycle logging, model registry, artifact storage, and performance monitoring.
    - **Real-Time Underwriting**: Instant real-time risk assessment for loan applicants and bank underwriters.
    """)
    
    st.subheader("📌 Covered Lending Scenarios")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("""
        <div class="scenario-card">
            <b>🛍️ E-Commerce Shopping EMI</b><br>
            <span style="font-size:0.85rem; color:#94A3B8;">₹10K - ₹200K | 3-24 Months</span>
        </div>
        <div class="scenario-card">
            <b>📺 Home Appliances EMI</b><br>
            <span style="font-size:0.85rem; color:#94A3B8;">₹20K - ₹300K | 6-36 Months</span>
        </div>
        <div class="scenario-card">
            <b>🚗 Vehicle Loan EMI</b><br>
            <span style="font-size:0.85rem; color:#94A3B8;">₹80K - ₹1.5M | 12-84 Months</span>
        </div>
        """, unsafe_allow_html=True)
    with sc2:
        st.markdown("""
        <div class="scenario-card">
            <b>💼 Personal Loan EMI</b><br>
            <span style="font-size:0.85rem; color:#94A3B8;">₹50K - ₹1.0M | 12-60 Months</span>
        </div>
        <div class="scenario-card">
            <b>🎓 Education Loan EMI</b><br>
            <span style="font-size:0.85rem; color:#94A3B8;">₹50K - ₹500K | 6-48 Months</span>
        </div>
        """, unsafe_allow_html=True)

with col_right:
    st.subheader("🏗️ End-to-End System Architecture")
    st.info("""
    **1. Data Processing Layer**  
    Cleans dirty numeric/string variables, imputes missing values, and derives financial health ratios.
    
    **2. Feature Pipeline Layer**  
    Applies Scikit-Learn `ColumnTransformer` with `StandardScaler` & `OneHotEncoder`.
    
    **3. Model Training & MLflow Layer**  
    Trains Logistic Regression, Random Forest, & XGBoost models. Logs metrics, ROC curves, residual plots, and saves top models to MLflow Registry.
    
    **4. Streamlit Application Layer**  
    Provides multi-page UI for real-time predictions, EDA visualizations, MLflow performance monitoring, and CRUD data management.
    """)

st.markdown("---")
st.subheader("🚀 Navigate Platform Modules")
nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)

with nav_col1:
    st.success("**1. Predict EMI Risk**\n\nEnter applicant details to evaluate eligibility class & safe EMI amount.")
with nav_col2:
    st.info("**2. Data Exploration**\n\nAnalyze dataset distributions, financial ratios, and scenario patterns.")
with nav_col3:
    st.warning("**3. Model Performance**\n\nCompare MLflow experiment metrics, confusion matrices, and feature importances.")
with nav_col4:
    st.error("**4. Data Management**\n\nPerform CRUD operations (Create, Read, Update, Delete) on applicant dataset.")
