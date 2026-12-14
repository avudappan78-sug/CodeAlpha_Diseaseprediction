# CodeAlpha_DiseasePrediction

**CodeAlpha Machine Learning Internship – Task 4: Disease Prediction from Medical Data**

Predicts the possibility of a disease from structured patient data using classification algorithms.

## Datasets (UCI ML Repository)
| Dataset | Target | Features |
|---|---|---|
| Heart Disease (Cleveland) | heart disease present / absent | age, sex, chest pain type, cholesterol, resting BP, max heart rate, ... |
| Diabetes (Pima Indians) | diabetic / non-diabetic | glucose, BMI, insulin, blood pressure, age, ... |
| Breast Cancer (Wisconsin) | malignant / benign | 30 cell-nucleus measurements |

## Algorithms
SVM (RBF), Logistic Regression, Random Forest, XGBoost

## Approach
1. Load data, handle missing values (`?` in heart data, hidden zeros in diabetes data) with **median imputation**
2. Scale features with **StandardScaler** (inside a Pipeline, so there is no data leakage)
3. Stratified 80/20 train-test split + 5-fold stratified cross-validation
4. Evaluate with **Accuracy, Precision, Recall, F1, ROC-AUC** (recall matters most in medical screening – a missed disease is costlier than a false alarm)
5. Save ROC curves, confusion matrix of the best model, and Random Forest feature importance

## How to run
```bash
pip install -r requirements.txt
python disease_prediction.py                    # all 3 datasets
python disease_prediction.py --datasets heart   # only one
```
Heart and diabetes data are downloaded automatically. If you are offline, download the files and run:
```bash
python disease_prediction.py --heart-csv processed.cleveland.data --diabetes-csv pima-indians-diabetes.data.csv
```
Results (CSV + PNG plots) are saved in the `outputs/` folder.

## Results – Breast Cancer (test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM | 0.974 | 1.000 | 0.929 | 0.963 | 0.995 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |
| Gradient Boosting* | 0.974 | 1.000 | 0.929 | 0.963 | 0.997 |

*Run with `xgboost` installed to get the real XGBoost numbers. Add your Heart and Diabetes results here after running.

## Disclaimer
Educational project only – not a medical diagnosis tool.
