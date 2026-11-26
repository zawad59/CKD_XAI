# Explainable AI on Ensemble Models for Predicting Chronic Kidney Disease

Code for the paper **"A Study on the Application of Explainable AI on Ensemble Models for Predictive Analysis of Chronic Kidney Disease"**, *IEEE Access*, vol. 13, 2025.
DOI: [10.1109/ACCESS.2025.3535692](https://doi.org/10.1109/ACCESS.2025.3535692)

**Authors:** K. M. Tawsik Jawad, Anusha Verma, Fathi Amsaad, Lamia Ashraf

---

## Overview

Chronic Kidney Disease (CKD) is often found late. This work builds accurate models that predict CKD from routine blood and urine tests, and then **explains each prediction** so a doctor can see which values drove it.

Main points:

- **Careful data handling.** Missing data is tested with Little's MCAR test, then filled in with a clinically sensible, regression-based method (no mean, median or KNN fill).
- **Doctor-guided features.** Features are chosen by 6 statistical methods and then checked by two nephrologists. The final set has 6 features: `hemo`, `sc`, `al`, `htn`, `age`, `dm`.
- **Strong models.** Logistic Regression, Naive Bayes, SVM, Decision Tree, Random Forest, AdaBoost and XGBoost all score 0.94 to 0.98 accuracy on the 6 features.
- **Two kinds of explanation.** Feature-based (LIME, SHAP, ALE, PDP) and example-based (Counterfactuals, Contrastive Explanation Models).
- **Trust scores.** Interpretability, Fidelity, FII and FAcc are computed for the ensemble models.

## Pipeline

1. Missing-value analysis (Little's MCAR test)
2. Imputation with linear regression on similar patients
3. Feature selection (correlation, Logit p-values, information gain, variance threshold, forward selection, RFE) and nephrologist review
4. SMOTE for class balance, then 10-fold Stratified K-Fold cross validation
5. Model training and tuning
6. Explainability (LIME, SHAP, ALE, PDP, Counterfactuals, CEM)
7. Interpretability and fidelity measures

## Dataset

- [UCI Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) (Apollo Hospital, India)
- 400 patients (250 CKD, 150 not CKD), 25 features (14 nominal, 11 numeric)
- Missing values are marked `?`. 12 of the 25 features have moderate to high missingness.
- Little's MCAR test (Fisher threshold 0.005) shows the data is **not** missing completely at random, so rows are not deleted.

## Methods

### Missing-value imputation
Rows with no missing values form a training set. For each feature with gaps, a linear regression is trained and used to fill the gaps from the features that are present. The approach was reviewed by two nephrologists.

### Feature selection
| Step | Method |
|---|---|
| Filter | Pearson correlation (threshold 0.5), Logit p < 0.005, information gain, variance threshold (0.75) |
| Wrapper | Forward selection and Recursive Feature Elimination with Logistic Regression |
| Rule | Keep a feature if at least two methods select it |
| Clinical review | Remove `sg`, `pcv`, `sod`, `pot`, `rbc`, `rbcc` |
| **Final features** | `hemo`, `sc`, `al`, `htn`, `age`, `dm` |

### Models and validation
SMOTE balances the classes. Evaluation uses 10-fold Stratified K-Fold. Random Forest was tuned by grid search (best: depth 14, 472 estimators).

## Results

Accuracy metrics with the 6 selected features:

| Model | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.97 | 0.97 | 0.97 | 0.97 |
| Naive Bayes | 0.95 | 0.95 | 0.95 | 0.94 |
| SVM | 0.98 | 0.98 | 0.98 | 0.98 |
| AdaBoost | 0.97 | 0.97 | 0.97 | 0.97 |
| XGBoost | 0.98 | 0.98 | 0.98 | 0.98 |
| Decision Tree | 0.98 | 0.98 | 0.98 | 0.96 |
| **Random Forest** | 0.98 | 0.99 | 0.98 | 0.98 |

Random Forest gave the best balance. Its cumulative confusion matrix shows 245 true CKD and 248 true non-CKD cases, with only 7 mistakes (2 false positives, 5 false negatives).

### What the explanations show
- **Top features:** `hemo`, `sc`, `al` (Random Forest feature importance).
- **LIME:** For CKD predictions, hemoglobin is low (about 10.9 or less), albumin is present, serum creatinine is high (above about 2.4) and diabetes is present. For non-CKD, hemoglobin is above about 13.5 and creatinine is low (below about 0.8).
- **SHAP:** `hemo`, `sc`, `al` and `dm` matter more than `htn` and `age`.
- **ALE and PDP:** The effect of hemoglobin peaks near 13.
- **Counterfactuals and CEM:** Show which feature changes would flip a prediction between CKD and non-CKD.

### Interpretability and fidelity

| Model | Interpretability | Fidelity | FII | FAcc |
|---|---|---|---|---|
| AdaBoost | 0.87 | 0.80 | 0.70 | 0.77 |
| Random Forest | 0.91 | 0.67 | 0.61 | 0.66 |
| XGBoost | 0.83 | 0.67 | 0.55 | 0.66 |

AdaBoost has the best FII. Random Forest has the best accuracy and interpretability. Interpretability uses cosine similarity between model and LIME importances. Fidelity is an F1 score between the features used by the ensemble and by a white-box Decision Tree.

## Repository structure

> TODO: fill this in from the repo contents (file and folder names, what each one does).

## Setup

> TODO: add install steps (Python version, `requirements.txt`, libraries for LIME, SHAP, counterfactuals and CEM).

## Usage

> TODO: add the commands or notebooks to run, in order.

## Limitations

- One hospital, one ethnic group, and no demographic variables.
- Many missing values and strong correlation between features.
- Some records have weak clinical evidence for the CKD label (noted by the nephrologists).
- The authors are building a richer dataset with Asgar Ali Hospital, Dhaka.

## Citation

```bibtex
@article{jawad2025xai_ckd,
  title   = {A Study on the Application of Explainable AI on Ensemble Models for Predictive Analysis of Chronic Kidney Disease},
  author  = {Jawad, K. M. Tawsik and Verma, Anusha and Amsaad, Fathi and Ashraf, Lamia},
  journal = {IEEE Access},
  volume  = {13},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3535692}
}
```
