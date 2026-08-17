# ML Assignment 2 — Complete Worked Solution

## 1. Selected dataset

The selected dataset is the **Breast Cancer Wisconsin (Diagnostic)** dataset from the UCI Machine Learning Repository. It contains 569 observations, 30 continuous features, and a binary diagnosis target. The features describe measurements derived from digitized fine-needle-aspirate images of breast masses. The UCI description confirms that the dataset is a classification dataset with no missing values [1].

The target convention used in this solution is `0 = malignant` and `1 = benign`. The data is split into 80% training data and 20% test data using stratification and `random_state=42`. Stratification preserves approximately the same class ratio in both subsets.

## 2. Model implementation

Five models are implemented on the same dataset. Logistic Regression and kNN are placed in pipelines with `StandardScaler`; this prevents large-scale variables from dominating the optimization or distance calculation. The Decision Tree, Gaussian Naive Bayes, and Random Forest are trained directly on the original numeric features.

The model configurations are as follows:

| Model | Configuration |
|---|---|
| Logistic Regression | `StandardScaler` followed by `LogisticRegression(max_iter=3000)` |
| Decision Tree | `DecisionTreeClassifier(max_depth=5)` |
| kNN | `StandardScaler` followed by `KNeighborsClassifier(n_neighbors=7)` |
| Naive Bayes | `GaussianNB()` |
| Random Forest | `RandomForestClassifier(n_estimators=300)` |

## 3. Evaluation metrics

Let `TP` denote true positives, `TN` true negatives, `FP` false positives, and `FN` false negatives. The positive class in this experiment is benign (`1`).

| Metric | Formula | Interpretation |
|---|---|---|
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | Fraction of all predictions that are correct. |
| Precision | `TP / (TP + FP)` | Among predicted positives, fraction that are truly positive. |
| Recall | `TP / (TP + FN)` | Among actual positives, fraction detected by the model. |
| F1 score | `2 × Precision × Recall / (Precision + Recall)` | Harmonic mean of precision and recall. |
| MCC | `(TP×TN − FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))` | Balanced correlation-like measure that uses all four confusion-matrix cells. |
| AUC | Area under the ROC curve | Measures ranking quality across classification thresholds. |

The AUC is computed from the predicted probability of the benign class rather than from hard class predictions.

## 4. Results

The following table is generated automatically by `model/train_models.py`.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |

### Confusion matrices

The rows are actual classes and the columns are predicted classes. The ordering is `[malignant, benign]`.

| Model | Confusion matrix |
|---|---|
| Logistic Regression | `[[41, 1], [1, 71]]` |
| Decision Tree | `[[39, 3], [6, 66]]` |
| kNN | `[[39, 3], [0, 72]]` |
| Naive Bayes | `[[38, 4], [3, 69]]` |
| Random Forest | `[[39, 3], [3, 69]]` |

## 5. Observations

**Logistic Regression:** Logistic Regression is the strongest model on this fixed split. It has the best accuracy, AUC, F1 score, and MCC. The nearly balanced error profile in its confusion matrix indicates that it does not achieve its performance by ignoring either class.

**Decision Tree:** The single Decision Tree is the weakest model in this experiment. Its restricted depth makes the model easier to interpret, but the resulting decision boundaries are less effective than the boundaries learned by the other models. The six misclassified benign cases also reduce recall and MCC.

**kNN:** kNN is the second-best model by accuracy and F1 score. It obtains recall of 1.0000 for the benign class, but it produces three false positives for malignant cases. Standardization is necessary because kNN is distance-based.

**Naive Bayes:** Gaussian Naive Bayes produces a useful baseline and a high AUC. Its lower accuracy than Logistic Regression is consistent with the simplifying assumption that features are conditionally independent within each class, whereas several biological measurements are correlated.

**Random Forest:** Random Forest substantially improves over the single Decision Tree and achieves the second-highest AUC. Combining many randomized trees reduces variance, but on this split it does not surpass Logistic Regression.

**Overall winner:** Logistic Regression is the overall winner for this dataset, split, and configuration. This conclusion should not be generalized to every possible split or hyperparameter setting; cross-validation and hyperparameter tuning could change the ranking.

## 6. Streamlit application

`app.py` implements the required frontend features. The left sidebar contains a model-selection dropdown and CSV uploader. The default test file is `data/test_data.csv`. When the uploaded file contains the `target` column, the app displays Accuracy, AUC, Precision, Recall, F1, MCC, a confusion matrix, and a classification report. When the target is absent, the app switches to prediction-only mode. The app also provides a downloadable predictions CSV.

## 7. Reproduction and deployment

Run the following commands from the project root:

```bash
pip install -r requirements.txt
python model/train_models.py
streamlit run app.py
```

For Streamlit Community Cloud, upload the entire project to GitHub, select `app.py` as the main file, and ensure that `requirements.txt` is in the repository root. The final submission PDF must replace the repository and app placeholders in `README.md` with the actual clickable links and include one screenshot showing execution in the BITS Virtual Lab.

## References

[1]: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic "UCI Machine Learning Repository: Breast Cancer Wisconsin (Diagnostic)"
