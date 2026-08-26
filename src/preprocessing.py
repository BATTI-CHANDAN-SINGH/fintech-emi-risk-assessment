import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Define Feature Groups
CATEGORICAL_FEATURES = [
    'gender', 'marital_status', 'education', 'employment_type',
    'company_type', 'house_type', 'existing_loans', 'emi_scenario'
]

NUMERICAL_FEATURES = [
    'age', 'monthly_salary', 'years_of_employment', 'monthly_rent',
    'family_size', 'dependents', 'school_fees', 'college_fees',
    'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
    'current_emi_amount', 'credit_score', 'bank_balance', 'emergency_fund',
    'requested_amount', 'requested_tenure'
]

DERIVED_RATIO_FEATURES = [
    'total_expenses', 'disposable_income', 'debt_to_income_ratio',
    'expense_to_income_ratio', 'affordability_ratio', 'emergency_fund_ratio'
]

ALL_FEATURE_COLUMNS = NUMERICAL_FEATURES + DERIVED_RATIO_FEATURES + CATEGORICAL_FEATURES
TARGET_CLASSIFICATION = 'emi_eligibility'
TARGET_REGRESSION = 'max_monthly_emi'


# Define Project Root Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(path):
    if os.path.exists(path):
        return path
    alt_path = os.path.join(BASE_DIR, path)
    if os.path.exists(alt_path):
        return alt_path
    return path


def load_dataset(file_path='data/emi_dataset.csv'):
    """
    Load dataset from primary file path, fallback to fallback dataset path if needed.
    """
    resolved_path = _resolve_path(file_path)
    if not os.path.exists(resolved_path):
        fallback_path = 'data/emi_prediction_dataset.csv'
        resolved_fallback = _resolve_path(fallback_path)
        if os.path.exists(resolved_fallback):
            resolved_path = resolved_fallback
        else:
            raise FileNotFoundError(f"Neither {file_path} nor {fallback_path} was found.")
    
    df = pd.read_csv(resolved_path, low_memory=False)
    return df


def clean_and_engineer_features(df):
    """
    Clean raw dataset, fix mixed types, handle missing values, and calculate derived financial ratios.
    """
    data = df.copy()
    
    # 1. Drop exact duplicate records
    data = data.drop_duplicates().reset_index(drop=True)
    
    # 2. Fix numeric columns with string/mixed types
    numeric_cols = [
        'age', 'monthly_salary', 'years_of_employment', 'monthly_rent',
        'family_size', 'dependents', 'school_fees', 'college_fees',
        'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
        'current_emi_amount', 'credit_score', 'bank_balance', 'emergency_fund',
        'requested_amount', 'requested_tenure'
    ]
    if TARGET_REGRESSION in data.columns:
        numeric_cols.append(TARGET_REGRESSION)
        
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
            
    # 3. Clean and standardize categorical strings
    if 'gender' in data.columns:
        gender_map = {
            'm': 'Male', 'male': 'Male', 'M': 'Male', 'MALE': 'Male',
            'f': 'Female', 'female': 'Female', 'F': 'Female', 'FEMALE': 'Female'
        }
        data['gender'] = data['gender'].astype(str).str.strip().map(lambda x: gender_map.get(x, x.capitalize()))
        data['gender'] = data['gender'].replace({'Nan': 'Male', 'None': 'Male'})

    for col in CATEGORICAL_FEATURES:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()
            data[col] = data[col].replace({'nan': 'Unknown', 'None': 'Unknown', '': 'Unknown'})

    # 4. Handle Missing Values in Numerical Features
    for col in NUMERICAL_FEATURES:
        if col in data.columns and data[col].isnull().sum() > 0:
            median_val = data[col].median()
            data[col] = data[col].fillna(median_val)
            
    if TARGET_REGRESSION in data.columns and data[TARGET_REGRESSION].isnull().sum() > 0:
        data[TARGET_REGRESSION] = data[TARGET_REGRESSION].fillna(data[TARGET_REGRESSION].median())
        
    if TARGET_CLASSIFICATION in data.columns and data[TARGET_CLASSIFICATION].isnull().sum() > 0:
        data[TARGET_CLASSIFICATION] = data[TARGET_CLASSIFICATION].fillna('Not_Eligible')

    # 5. Engineer Derived Financial Ratios
    # total_expenses
    data['total_expenses'] = (
        data['monthly_rent'].fillna(0) +
        data['school_fees'].fillna(0) +
        data['college_fees'].fillna(0) +
        data['travel_expenses'].fillna(0) +
        data['groceries_utilities'].fillna(0) +
        data['other_monthly_expenses'].fillna(0)
    )
    
    # disposable_income = monthly_salary - total_expenses - current_emi_amount
    data['disposable_income'] = data['monthly_salary'] - data['total_expenses'] - data['current_emi_amount']
    
    # debt_to_income_ratio = current_emi_amount / monthly_salary
    salary_safe = np.maximum(data['monthly_salary'].values, 1.0)
    data['debt_to_income_ratio'] = data['current_emi_amount'] / salary_safe
    
    # expense_to_income_ratio = total_expenses / monthly_salary
    data['expense_to_income_ratio'] = data['total_expenses'] / salary_safe
    
    # affordability_ratio = bank_balance / requested_amount
    req_amt_safe = np.maximum(data['requested_amount'].values, 1.0)
    data['affordability_ratio'] = data['bank_balance'] / req_amt_safe
    
    # emergency_fund_ratio = emergency_fund / monthly_salary
    data['emergency_fund_ratio'] = data['emergency_fund'] / salary_safe

    return data


def create_preprocessor_pipeline():
    """
    Build Scikit-Learn ColumnTransformer for numerical scaling and categorical encoding.
    """
    num_cols = NUMERICAL_FEATURES + DERIVED_RATIO_FEATURES
    
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, CATEGORICAL_FEATURES)
        ]
    )
    
    return preprocessor


def get_feature_names(preprocessor):
    """
    Extract transformed feature names from fitted ColumnTransformer.
    """
    feature_names = []
    
    # Numerical features
    num_cols = NUMERICAL_FEATURES + DERIVED_RATIO_FEATURES
    feature_names.extend(num_cols)
    
    # Categorical one-hot encoded features
    cat_pipeline = preprocessor.named_transformers_['cat']
    encoder = cat_pipeline.named_steps['encoder']
    encoded_cat_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names.extend(list(encoded_cat_names))
    
    return feature_names


def prepare_data_splits(df=None, file_path='data/emi_dataset.csv', test_size=0.10, val_size=0.10, random_state=42):
    """
    Return stratified 80/10/10 train, validation, and test splits for classification and regression targets.
    """
    if df is None:
        raw_df = load_dataset(file_path)
    else:
        raw_df = df
        
    clean_df = clean_and_engineer_features(raw_df)
    
    X = clean_df[ALL_FEATURE_COLUMNS]
    y_cls = clean_df[TARGET_CLASSIFICATION]
    y_reg = clean_df[TARGET_REGRESSION]
    
    # First split: 80% train, 20% temp (val + test)
    X_train, X_temp, y_train_cls, y_temp_cls, y_train_reg, y_temp_reg = train_test_split(
        X, y_cls, y_reg,
        test_size=(test_size + val_size),
        random_state=random_state,
        stratify=y_cls
    )
    
    # Second split: 50% of temp to val (10% total), 50% of temp to test (10% total)
    X_val, X_test, y_val_cls, y_test_cls, y_val_reg, y_test_reg = train_test_split(
        X_temp, y_temp_cls, y_temp_reg,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp_cls
    )
    
    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train_cls': y_train_cls, 'y_val_cls': y_val_cls, 'y_test_cls': y_test_cls,
        'y_train_reg': y_train_reg, 'y_val_reg': y_val_reg, 'y_test_reg': y_test_reg,
        'clean_df': clean_df
    }


def save_preprocessor(preprocessor, filepath='models/preprocessor.joblib'):
    """
    Save fitted preprocessor pipeline artifact.
    """
    if not os.path.isabs(filepath):
        filepath = os.path.join(BASE_DIR, filepath)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(preprocessor, filepath)
    print(f"Saved preprocessor to {filepath}")


def load_preprocessor(filepath='models/preprocessor.joblib'):
    """
    Load fitted preprocessor pipeline artifact.
    """
    resolved = _resolve_path(filepath)
    if os.path.exists(resolved):
        return joblib.load(resolved)
    else:
        raise FileNotFoundError(f"Preprocessor file not found at {filepath}")


if __name__ == '__main__':
    print("Testing preprocessing pipeline...")
    data_dict = prepare_data_splits()
    X_train = data_dict['X_train']
    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape: {data_dict['X_val'].shape}")
    print(f"X_test shape: {data_dict['X_test'].shape}")
    
    preprocessor = create_preprocessor_pipeline()
    X_train_transformed = preprocessor.fit_transform(X_train)
    save_preprocessor(preprocessor)
    print(f"Transformed X_train shape: {X_train_transformed.shape}")
    print("Preprocessing completed successfully!")
