# Week 2: Supervised Machine Learning Models

This project demonstrates regression and classification with Scikit-learn.

## Datasets
- Diabetes dataset (built into Scikit-learn): regression on a numerical disease-progression measure.
- Breast Cancer Wisconsin dataset (built into Scikit-learn): binary classification. In this library, 0 = malignant and 1 = benign. Educational use only; not a medical diagnostic tool.

## Models
Linear Regression; Logistic Regression; Decision Tree (regression and classification); Random Forest (regression and classification); K-Nearest Neighbors (regression and classification).

## Run on Windows
1. Open Command Prompt in this folder.
2. Install: `python -m pip install -r requirements.txt`
3. Run: `python train_models.py`

## Outputs
The script creates an `outputs` folder with comparison CSV files, a regression actual-vs-predicted chart, a classification confusion matrix, a Random Forest feature-importance chart, a classification report and a run summary.

## Evaluation
Regression: MAE, RMSE and R-squared. Classification: accuracy, precision, recall, F1-score and ROC-AUC.

## Method
Data is split into training and test sets. Scaling is performed inside Scikit-learn pipelines for Logistic Regression and KNN to ensure the scaler is fitted on training data only. Tree models do not need scaling for this exercise. Fixed random seeds help reproducibility.
