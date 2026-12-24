
# CUSTOMER CHURN PREDICTION - FINAL MODEL EVALUATION


import pandas as pd
import numpy as np
import joblib
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# STEP 1: LOAD DATASET

df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

print("\nDataset loaded:", df.shape)

df = df.drop(columns=["customerID"])

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

median_value = X_train["TotalCharges"].median()

X_train["TotalCharges"] = X_train["TotalCharges"].fillna(median_value)
X_test["TotalCharges"] = X_test["TotalCharges"].fillna(median_value)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# STEP 2: FEATURE ENGINEERING

def create_features(data):

    data = data.copy()

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Medium", "Long", "Loyal"]
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["TotalServices"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["AverageMonthlySpend"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    data["HasMultipleServices"] = (
        data["TotalServices"] > 1
    ).astype(int)

    return data


X_train = create_features(X_train)
X_test = create_features(X_test)

print("\nFeature engineering completed!")
print("Training features:", X_train.shape[1])


# STEP 3: PREPROCESSING

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])


# STEP 4: CREATE AND TRAIN TUNED XGBOOST MODEL


scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

xgb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining tuned XGBoost model...")

xgb_pipeline.fit(X_train, y_train)

print("Model training completed!")


# STEP 5: FINAL TEST EVALUATION

y_probabilities = xgb_pipeline.predict_proba(X_test)[:, 1]

selected_threshold = 0.45

y_predictions = (
    y_probabilities >= selected_threshold
).astype(int)

roc_auc = roc_auc_score(y_test, y_probabilities)
f1 = f1_score(y_test, y_predictions)
precision = precision_score(y_test, y_predictions)
recall = recall_score(y_test, y_predictions)

print("\n========== FINAL TEST RESULTS ==========")

print(f"ROC-AUC:  {roc_auc:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:   {recall:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_predictions,
    target_names=["No Churn", "Churn"]
))


# STEP 6: CONFUSION MATRIX


cm = confusion_matrix(y_test, y_predictions)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Churn - Confusion Matrix")

plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")
plt.show()

# STEP 7: ROC CURVE

from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test, y_probabilities)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"XGBoost AUC = {roc_auc:.3f}"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final ROC Curve - Customer Churn")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("reports/final_roc_curve.png")
plt.show()


# STEP 8: SAVE TRAINED MODEL

os.makedirs("models", exist_ok=True)

joblib.dump(
    xgb_pipeline,
    "models/churn_model.joblib"
)

print("\nModel saved successfully!")
print("Location: models/churn_model.joblib")

print("\n========== TASK 4 EVALUATION COMPLETED ==========")
