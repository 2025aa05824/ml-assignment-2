# =========================================================
# Machine Learning Assignment 2
# Final Tuned & Cross-Validated Version
# =========================================================

import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# =========================================================
# 1. Load Dataset
# =========================================================

data_path = os.path.join("data", "bank-full.csv")
df = pd.read_csv(data_path, sep=";")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)


# =========================================================
# 2. Preprocessing
# =========================================================

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])

X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train Size:", X_train.shape)
print("Test Size:", X_test.shape)


# =========================================================
# 3. Define Models + Parameter Grids
# =========================================================

models_and_parameters = {

    "Logistic Regression": (
        LogisticRegression(max_iter=5000),
        {
            "C": [0.1, 0.5, 1],
            "class_weight": [None, "balanced"]
        }
    ),

    "Decision Tree": (
        DecisionTreeClassifier(),
        {
            "max_depth": [5, 10, 15],
            "class_weight": [None, "balanced"]
        }
    ),

    "KNN": (
        KNeighborsClassifier(),
        {
            "n_neighbors": [5, 7, 9]
        }
    ),

    "Naive Bayes": (
        GaussianNB(),
        {}
    ),

    "Random Forest": (
        RandomForestClassifier(),
        {
            "n_estimators": [100, 200],
            "max_depth": [10, 15],
            "class_weight": [None, "balanced"]
        }
    ),

    "XGBoost": (
        XGBClassifier(eval_metric="logloss", use_label_encoder=False),
        {
            "n_estimators": [100, 200],
            "max_depth": [4, 6],
            "learning_rate": [0.05, 0.1]
        }
    )
}


# =========================================================
# 4. Cross Validation Setup
# =========================================================

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
save_dir = os.path.join("model", "saved_models")
os.makedirs(save_dir, exist_ok=True)


# =========================================================
# 5. Training, Tuning & Evaluation
# =========================================================

for name, (model, params) in models_and_parameters.items():

    print("\n=====================================")
    print(f"Tuning & Training {name}")
    print("=====================================")

    # Add scaling for models that need it
    if name in ["Logistic Regression", "KNN"]:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        param_grid = {f"model__{k}": v for k, v in params.items()}
    else:
        pipeline = model
        param_grid = params

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    print("Best Parameters:", grid.best_params_)

    y_pred = best_model.predict(X_test)

    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    else:
        auc = roc_auc_score(y_test, y_pred)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    print("Accuracy:", acc)
    print("AUC:", auc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1:", f1)
    print("MCC:", mcc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    results.append([name, acc, auc, prec, rec, f1, mcc])

    # Save best model
    model_filename = name.replace(" ", "_") + "_tuned.pkl"
    model_path = os.path.join(save_dir, model_filename)

    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)


# =========================================================
# 6. Final Comparison Table
# =========================================================

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
)

print("\n=====================================")
print("FINAL TUNED MODEL COMPARISON")
print("=====================================")
print(results_df)

results_df.to_csv("model/tuned_model_comparison.csv", index=False)

print("\nAll tuned models trained and saved successfully!")
