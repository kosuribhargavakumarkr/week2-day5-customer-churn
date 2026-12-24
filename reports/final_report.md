# Customer Churn Prediction - Final Project Report

## 1. Project Overview

The objective of this project is to develop a Machine Learning model that predicts whether a telecom customer is likely to leave the company.

The model helps businesses identify customers at risk of churn and take suitable customer-retention actions.

## 2. Dataset

- Dataset: Telco Customer Churn
- Total records: 7,043
- Original input features: 19
- Training records: 5,634
- Testing records: 1,409
- Target variable: Churn
- Classes: Yes and No

## 3. Methodology

The following steps were performed:

1. Data loading and exploratory data analysis.
2. Missing-value handling.
3. Feature engineering.
4. Numerical and categorical preprocessing.
5. Baseline Logistic Regression and Random Forest models.
6. XGBoost model training and hyperparameter tuning.
7. Classification threshold selection.
8. Final model evaluation.

Four additional features were created:

- TenureGroup
- TotalServices
- AverageMonthlySpend
- HasMultipleServices

## 4. Selected Model

Final selected model: XGBoost Classifier.

Best hyperparameters:

- n_estimators: 200
- max_depth: 3
- learning_rate: 0.05
- subsample: 0.9
- colsample_bytree: 0.8
- min_child_weight: 5

Classification threshold: 0.45

## 5. Final Test Results

The model was evaluated on the untouched test dataset.

- ROC-AUC: 0.8463
- F1-score: 0.6212
- Precision: 0.4968
- Recall: 0.8289

Confusion Matrix:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 721 | 314 |
| Actual Churn | 64 | 310 |

The model correctly identified 310 out of 374 actual churn customers.

## 6. Important Features

The top five important features identified by XGBoost were:

1. Month-to-month contract
2. No Tech Support
3. No Online Security
4. Fiber optic Internet
5. DSL Internet

These features contribute strongly to the model's predictions.

## 7. Business Recommendations

- Encourage month-to-month customers to consider long-term contracts.
- Improve technical support services.
- Offer suitable online security packages.
- Monitor customer satisfaction across internet service types.
- Identify high-risk customers and provide targeted retention offers.

## 8. Limitations

- The dataset represents a sample telecom customer population.
- Some customers may be incorrectly predicted as likely to churn.
- Feature importance does not establish causation.
- Model performance may change on new customer populations.

## 9. Conclusion

The XGBoost model achieved a ROC-AUC of 0.8463 and churn recall of 82.89% on the test dataset.

The model exceeded the business target of identifying at least 75% of churn customers.

The trained model was saved using Joblib, and a reusable Python prediction script was developed to generate customer churn predictions in CSV format.
