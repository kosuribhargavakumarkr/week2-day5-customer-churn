
# CUSTOMER CHURN - NEW CUSTOMER PREDICTION


import pandas as pd
import numpy as np
import joblib
import os
import sys


# STEP 1: LOAD SAVED MODEL


MODEL_PATH = "models/churn_model.joblib"
THRESHOLD = 0.45

model = joblib.load(MODEL_PATH)

print("Customer churn model loaded successfully!")


# STEP 2: FEATURE ENGINEERING


def create_features(data):

    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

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


# STEP 3: READ NEW CUSTOMER DATA


if len(sys.argv) < 2:
    print("\nUsage:")
    print("python src/predict_new.py data/new_customers.csv")
    sys.exit(1)

input_file = sys.argv[1]

if not os.path.exists(input_file):
    print("Input CSV file not found:", input_file)
    sys.exit(1)

new_customers = pd.read_csv(input_file)

print("\nNew customer records loaded:", len(new_customers))


# STEP 4: PREPARE CUSTOMER FEATURES


customer_ids = (
    new_customers["customerID"].copy()
    if "customerID" in new_customers.columns
    else pd.Series(
        range(1, len(new_customers) + 1),
        name="customerID"
    )
)

if "Churn" in new_customers.columns:
    new_customers = new_customers.drop(columns=["Churn"])

if "customerID" in new_customers.columns:
    new_customers = new_customers.drop(columns=["customerID"])

new_customers = create_features(new_customers)

# STEP 5: PREDICT CHURN


churn_probabilities = model.predict_proba(
    new_customers
)[:, 1]

churn_predictions = (
    churn_probabilities >= THRESHOLD
).astype(int)


# STEP 6: CREATE PREDICTION RESULTS

results = pd.DataFrame({
    "customerID": customer_ids,
    "Churn_Probability": churn_probabilities,
    "Churn_Prediction": churn_predictions,
    "Churn_Status": np.where(
        churn_predictions == 1,
        "Likely to Churn",
        "Not Likely to Churn"
    )
})


# STEP 7: SAVE PREDICTIONS

os.makedirs("predictions", exist_ok=True)

output_file = "predictions/predictions.csv"

results.to_csv(output_file, index=False)

print("\n========== PREDICTION RESULTS ==========")

print(results.head(10))

print("\nTotal customers:", len(results))

print(
    "Likely to churn:",
    (churn_predictions == 1).sum()
)

print(
    "Not likely to churn:",
    (churn_predictions == 0).sum()
)

print("\nPredictions saved successfully!")
print("Output file:", output_file)
