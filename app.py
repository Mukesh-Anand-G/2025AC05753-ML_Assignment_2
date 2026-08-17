from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="WDBC Classifier Lab", page_icon="ML", layout="wide")

@st.cache_data
def dataset_info():
    data = load_breast_cancer(as_frame=True)
    return data.feature_names.tolist(), data.target_names.tolist()

@st.cache_resource
def load_models():
    names = ["Logistic Regression", "Decision Tree", "kNN", "Naive Bayes", "Random Forest"]
    models = {}
    for name in names:
        path = MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib"
        if not path.exists():
            st.error("Model files are missing. Run: python model/train_models.py")
            st.stop()
        models[name] = joblib.load(path)
    return models

features, target_names = dataset_info()
models = load_models()

st.title("Breast Cancer Wisconsin Diagnostic Classifier")
st.write("An interactive comparison of five supervised classification models trained on the UCI Breast Cancer Wisconsin (Diagnostic) dataset.")

with st.sidebar:
    st.header("Experiment controls")
    selected_model = st.selectbox("Choose a model", list(models.keys()))
    uploaded = st.file_uploader("Upload test data (CSV)", type=["csv"])
    st.caption("The CSV should contain the 30 dataset feature columns. Include target for evaluation metrics; omit it for prediction-only use.")

if uploaded is None:
    test_df = pd.read_csv(DATA_DIR / "test_data.csv")
    source_label = "Bundled test_data.csv"
else:
    test_df = pd.read_csv(uploaded)
    source_label = uploaded.name

missing = [feature for feature in features if feature not in test_df.columns]
if missing:
    st.error(f"The uploaded file is missing {len(missing)} required feature columns. Example: {missing[:3]}")
    st.stop()

X = test_df[features]
model = models[selected_model]
predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

st.info(f"Data source: {source_label} | Rows evaluated: {len(test_df)} | Selected model: {selected_model}")

if "target" in test_df.columns:
    y_true = test_df["target"].astype(int)
    metric_values = {
        "Accuracy": accuracy_score(y_true, predictions),
        "AUC": roc_auc_score(y_true, probabilities),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1 Score": f1_score(y_true, predictions, zero_division=0),
        "MCC": matthews_corrcoef(y_true, predictions),
    }
    columns = st.columns(6)
    for column, (label, value) in zip(columns, metric_values.items()):
        column.metric(label, f"{value:.4f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_true, predictions, labels=[0, 1])
        st.dataframe(pd.DataFrame(cm, index=["Actual malignant", "Actual benign"], columns=["Predicted malignant", "Predicted benign"]), use_container_width=True)
    with right:
        st.subheader("Classification report")
        report = classification_report(y_true, predictions, target_names=["malignant", "benign"], output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)
else:
    st.warning("No target column was found, so evaluation metrics and the confusion matrix are unavailable. Predictions are shown below.")

result = test_df.copy()
result["predicted_class"] = predictions
result["predicted_label"] = np.where(predictions == 0, "malignant", "benign")
result["benign_probability"] = probabilities
st.subheader("Predictions")
st.dataframe(result[["predicted_class", "predicted_label", "benign_probability"]].head(100), use_container_width=True)
st.download_button("Download predictions", result.to_csv(index=False), "predictions.csv", "text/csv")

st.caption("Educational demonstration only. This application is not a medical diagnostic tool.")
