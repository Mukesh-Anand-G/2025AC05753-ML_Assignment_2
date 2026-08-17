# Machine Learning Assignment 2: Classification and Streamlit Deployment

## a. Problem Statement

The objective is to implement and compare five classification algorithms on one public classification dataset, calculate the required evaluation metrics, and expose the trained models through an interactive Streamlit application. The application accepts a CSV test file, allows the user to select a model, displays evaluation results when labels are present, and provides predictions.

## b. Dataset Description

This project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset from the UCI Machine Learning Repository (Dataset ID: 17). It contains 569 instances and 30 real-valued input features, satisfying the assignment minimums of 500 instances and 12 features. The features are computed from digitized fine-needle-aspirate images of breast masses and describe cell-nucleus characteristics such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. The dataset has no missing values. The target is binary: `0 = malignant` and `1 = benign`.

**Source:** [UCI Machine Learning Repository - Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

## c. Github Repository Link

| Item | Link |
| --- | --- |
| GitHub Repository | [[https://github.com/2025AC05753/2025AC05753-ML_Assignment_2](https://github.com/Mukesh-Anand-G/2025AC05753-ML_Assignment_2)] |
| Live Streamlit App | [https://2025ac05753-ml-assignment-2-solution-2025ac05753.streamlit.app](https://2025ac05753-ml-assignment-2-solution-2025ac05753.streamlit.app) |

## d. Models Used

The following models are trained using the same stratified 80:20 train-test split with `random_state=42`:

1. **Logistic Regression** with `StandardScaler` pipeline and `max_iter=3000`.
2. **Decision Tree Classifier** with `max_depth=5`.
3. **k-Nearest Neighbors (kNN)** with `StandardScaler` pipeline and `k=7`.
4. **Gaussian Naive Bayes**.
5. **Random Forest (Ensemble)** with 300 trees.

Scaling is used for Logistic Regression and kNN because distance-based and coefficient-based optimization can be sensitive to feature magnitudes. Tree-based models and Gaussian Naive Bayes are used without a scaling pipeline.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |

### Observations

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | This is the strongest overall model on this split. It achieves the highest accuracy, AUC, F1 score, and MCC, indicating strong discrimination and balanced classification quality. Standardization is important because the 30 features have different numerical scales. |
| Decision Tree | The tree is easy to interpret but performs worst among the five models on this split. A single tree can create unstable, axis-aligned partitions and may underfit when its depth is restricted. |
| kNN | kNN performs very well and reaches perfect recall for the benign class on this test split. Its performance benefits from feature standardization, although prediction requires comparing each new sample with stored training observations. |
| Naive Bayes | Gaussian Naive Bayes gives a reasonable baseline and a high AUC, but its conditional-independence assumption is restrictive because many nucleus measurements are correlated. |
| Random Forest (Ensemble) | Random Forest improves substantially over the single decision tree and obtains a high AUC. Its ensemble averaging reduces variance, although it does not exceed Logistic Regression on this particular split. |
| Overall Winner | **Logistic Regression** is the overall winner for this experiment because it has the best combined accuracy, AUC, F1, and MCC. The conclusion is specific to the chosen split and hyperparameters. |

## Repository Structure

```
2025AC05753-ML_Assignment_2/
├── app.py
├── metrics.json
├── README.md
├── requirements.txt
├── solution_report.md
├── asset/
│   └── Screenshot 2026-08-17 230839.png
├── data/
│   └── test_data.csv
└── model/
    ├── train_models.py
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    └── random_forest.joblib
```

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python model/train_models.py
streamlit run app.py
```

## Streamlit Features Implemented

- Dataset upload option (CSV)
- Model selection dropdown
- Display of all 6 evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC)
- Confusion matrix
- Classification report
- Predictions table with download option

## References

[1] UCI Machine Learning Repository - Breast Cancer Wisconsin (Diagnostic): https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
