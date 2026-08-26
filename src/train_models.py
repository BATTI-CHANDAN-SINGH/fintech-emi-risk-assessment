import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)

import mlflow
import mlflow.sklearn
import mlflow.xgboost

from preprocessing import (
    prepare_data_splits, create_preprocessor_pipeline,
    save_preprocessor, get_feature_names, ALL_FEATURE_COLUMNS
)

# Setup MLflow Experiment
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "EMIPredict_Risk_Assessment"
mlflow.set_experiment(EXPERIMENT_NAME)


def save_plot_artifact(fig, filename):
    os.makedirs("models/artifacts", exist_ok=True)
    filepath = os.path.join("models/artifacts", filename)
    fig.savefig(filepath, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return filepath


def train_and_eval_classification():
    print("--- Starting Classification Pipeline ---", flush=True)
    data_dict = prepare_data_splits()
    X_train = data_dict['X_train']
    X_val = data_dict['X_val']
    X_test = data_dict['X_test']
    
    y_train_cls_raw = data_dict['y_train_cls']
    y_val_cls_raw = data_dict['y_val_cls']
    y_test_cls_raw = data_dict['y_test_cls']

    # Label Encode Target Classes
    label_encoder = LabelEncoder()
    y_train_cls = label_encoder.fit_transform(y_train_cls_raw)
    y_val_cls = label_encoder.transform(y_val_cls_raw)
    y_test_cls = label_encoder.transform(y_test_cls_raw)
    
    # Save Label Encoder
    joblib.dump(label_encoder, 'models/label_encoder.joblib')
    class_names = label_encoder.classes_
    print(f"Target Classes: {class_names}", flush=True)

    # Fit & Save Preprocessor
    preprocessor = create_preprocessor_pipeline()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    save_preprocessor(preprocessor, 'models/preprocessor.joblib')
    
    feature_names = get_feature_names(preprocessor)

    # Fast & Accurate Classifiers to Train
    classifiers = {
        "Logistic_Regression": LogisticRegression(max_iter=500, random_state=42),
        "Random_Forest_Classifier": RandomForestClassifier(n_estimators=50, max_depth=12, max_samples=0.5, random_state=42, n_jobs=-1),
        "XGBoost_Classifier": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method='hist', random_state=42, n_jobs=-1)
    }

    results = {}
    best_clf_model = None
    best_clf_score = -1.0
    best_clf_name = None

    for name, model in classifiers.items():
        print(f"\nTraining Classifier: {name}...", flush=True)
        with mlflow.start_run(run_name=f"Cls_{name}"):
            model.fit(X_train_trans, y_train_cls)
            y_pred = model.predict(X_test_trans)
            y_proba = model.predict_proba(X_test_trans) if hasattr(model, "predict_proba") else None

            # Calculate Metrics
            acc = float(accuracy_score(y_test_cls, y_pred))
            prec = float(precision_score(y_test_cls, y_pred, average='weighted', zero_division=0))
            rec = float(recall_score(y_test_cls, y_pred, average='weighted', zero_division=0))
            f1 = float(f1_score(y_test_cls, y_pred, average='weighted', zero_division=0))
            
            roc_auc = 0.0
            if y_proba is not None:
                try:
                    roc_auc = float(roc_auc_score(y_test_cls, y_proba, multi_class='ovr', average='weighted'))
                except Exception:
                    roc_auc = 0.0

            # Log Hyperparams & Metrics to MLflow
            params = model.get_params()
            for p, v in params.items():
                if isinstance(v, (int, float, str, bool)):
                    mlflow.log_param(p, v)

            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc", roc_auc)

            # Confusion Matrix Plot Artifact
            cm = confusion_matrix(y_test_cls, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_title(f"Confusion Matrix - {name}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            cm_path = save_plot_artifact(fig, f"cm_{name}.png")
            mlflow.log_artifact(cm_path)

            # Feature Importance Plot (for RF & XGB)
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                top_idx = np.argsort(importances)[-15:]
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.barh([feature_names[i] for i in top_idx], importances[top_idx], color='teal')
                ax.set_title(f"Top 15 Feature Importances - {name}")
                fi_path = save_plot_artifact(fig, f"fi_{name}.png")
                mlflow.log_artifact(fi_path)

            # Log Model Binary into MLflow
            if "XGB" in name:
                mlflow.xgboost.log_model(model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model, artifact_path="model")

            results[name] = {
                "accuracy": acc, "precision": prec, "recall": rec,
                "f1_score": f1, "roc_auc": roc_auc
            }
            print(f"Results for {name}: Accuracy={acc:.4f}, F1={f1:.4f}, ROC-AUC={roc_auc:.4f}", flush=True)

            if f1 > best_clf_score:
                best_clf_score = f1
                best_clf_model = model
                best_clf_name = name

    print(f"\nBest Classification Model: {best_clf_name} with F1={best_clf_score:.4f}", flush=True)
    joblib.dump(best_clf_model, 'models/best_classifier.joblib')
    
    # Register Best Classification Model in MLflow Model Registry
    with mlflow.start_run(run_name=f"Registry_{best_clf_name}"):
        mlflow.log_param("best_classification_model", best_clf_name)
        mlflow.log_metric("best_f1_score", best_clf_score)
        if "XGB" in best_clf_name:
            mlflow.xgboost.log_model(best_clf_model, artifact_path="best_classifier", registered_model_name="EMI_Classification_Model")
        else:
            mlflow.sklearn.log_model(best_clf_model, artifact_path="best_classifier", registered_model_name="EMI_Classification_Model")

    return results, best_clf_name


def train_and_eval_regression():
    print("\n--- Starting Regression Pipeline ---", flush=True)
    data_dict = prepare_data_splits()
    X_train = data_dict['X_train']
    X_val = data_dict['X_val']
    X_test = data_dict['X_test']
    
    y_train_reg = data_dict['y_train_reg'].values
    y_val_reg = data_dict['y_val_reg'].values
    y_test_reg = data_dict['y_test_reg'].values

    # Load preprocessor
    preprocessor = joblib.load('models/preprocessor.joblib')
    X_train_trans = preprocessor.transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)

    # Fast & Accurate Regressors to Train
    regressors = {
        "Linear_Regression": LinearRegression(),
        "Random_Forest_Regressor": RandomForestRegressor(n_estimators=50, max_depth=12, max_samples=0.5, random_state=42, n_jobs=-1),
        "XGBoost_Regressor": XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method='hist', random_state=42, n_jobs=-1)
    }

    results = {}
    best_reg_model = None
    best_reg_rmse = float('inf')
    best_reg_name = None

    for name, model in regressors.items():
        print(f"\nTraining Regressor: {name}...", flush=True)
        with mlflow.start_run(run_name=f"Reg_{name}"):
            model.fit(X_train_trans, y_train_reg)
            y_pred = model.predict(X_test_trans)

            # Calculate Metrics
            rmse = float(np.sqrt(mean_squared_error(y_test_reg, y_pred)))
            mae = float(mean_absolute_error(y_test_reg, y_pred))
            r2 = float(r2_score(y_test_reg, y_pred))
            mape = float(mean_absolute_percentage_error(y_test_reg, y_pred))

            # Log Parameters & Metrics
            params = model.get_params()
            for p, v in params.items():
                if isinstance(v, (int, float, str, bool)):
                    mlflow.log_param(p, v)

            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2_score", r2)
            mlflow.log_metric("mape", mape)

            # Residual & Prediction vs Actual Plot Artifact
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Scatter Plot (Actual vs Predicted)
            sample_idx = np.random.choice(len(y_test_reg), size=min(2000, len(y_test_reg)), replace=False)
            ax1.scatter(y_test_reg[sample_idx], y_pred[sample_idx], alpha=0.3, color='indigo')
            ax1.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
            ax1.set_title(f"Actual vs Predicted - {name}")
            ax1.set_xlabel("Actual Max EMI (INR)")
            ax1.set_ylabel("Predicted Max EMI (INR)")

            # Residuals Distribution
            residuals = y_test_reg - y_pred
            sns.histplot(residuals[sample_idx], kde=True, ax=ax2, color='coral')
            ax2.set_title(f"Residuals Distribution - {name}")
            ax2.set_xlabel("Residual (Actual - Predicted)")

            plt.tight_layout()
            res_path = save_plot_artifact(fig, f"reg_residuals_{name}.png")
            mlflow.log_artifact(res_path)

            # Feature Importance Plot
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                top_idx = np.argsort(importances)[-15:]
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.barh([feature_names[i] for i in top_idx], importances[top_idx], color='darkgreen')
                ax.set_title(f"Top 15 Feature Importances - {name}")
                fi_path = save_plot_artifact(fig, f"reg_fi_{name}.png")
                mlflow.log_artifact(fi_path)

            # Log Model Binary into MLflow
            if "XGB" in name:
                mlflow.xgboost.log_model(model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model, artifact_path="model")

            results[name] = {
                "rmse": rmse, "mae": mae, "r2_score": r2, "mape": mape
            }
            print(f"Results for {name}: RMSE={rmse:.2f} INR, MAE={mae:.2f} INR, R²={r2:.4f}", flush=True)

            if rmse < best_reg_rmse:
                best_reg_rmse = rmse
                best_reg_model = model
                best_reg_name = name

    print(f"\nBest Regression Model: {best_reg_name} with RMSE={best_reg_rmse:.2f} INR", flush=True)
    joblib.dump(best_reg_model, 'models/best_regressor.joblib')

    # Register Best Regression Model in MLflow Model Registry
    with mlflow.start_run(run_name=f"Registry_{best_reg_name}"):
        mlflow.log_param("best_regression_model", best_reg_name)
        mlflow.log_metric("best_rmse", best_reg_rmse)
        if "XGB" in best_reg_name:
            mlflow.xgboost.log_model(best_reg_model, artifact_path="best_regressor", registered_model_name="EMI_Regression_Model")
        else:
            mlflow.sklearn.log_model(best_reg_model, artifact_path="best_regressor", registered_model_name="EMI_Regression_Model")

    return results, best_reg_name


if __name__ == '__main__':
    cls_results, best_cls_name = train_and_eval_classification()
    reg_results, best_reg_name = train_and_eval_regression()

    metrics_summary = {
        "classification": cls_results,
        "best_classification_model": best_cls_name,
        "regression": reg_results,
        "best_regression_model": best_reg_name
    }

    with open('models/metrics_summary.json', 'w') as f:
        json.dump(metrics_summary, f, indent=4)
        
    print("\n==============================================", flush=True)
    print("ALL MODELS TRAINED AND MLFLOW LOGGING COMPLETE!", flush=True)
    print(f"Best Classification Model: {best_cls_name}", flush=True)
    print(f"Best Regression Model:     {best_reg_name}", flush=True)
    print("==============================================", flush=True)
