
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from config import (
    CLEANED_DATA_FILE,
    MODEL_DIR,
    MODEL_FILE,
    MODEL_INFO_FILE,
    MODEL_COMPARISON_FILE
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

if not os.path.exists(CLEANED_DATA_FILE):
    raise FileNotFoundError(
        "Dataset not found. First run: python generate_dataset.py"
    )

df = pd.read_csv(CLEANED_DATA_FILE)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# 2. SELECT FEATURES
# ==========================================

target = "fraud"

numeric_features = [
    "amount",
    "transaction_hour",
    "account_balance",
    "previous_amount",
    "transaction_frequency",
    "is_new_device",
    "is_new_location"
]

categorical_features = [
    "transaction_type",
    "device_type",
    "location"
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df[target].astype(int)

if y.nunique() < 2:
    raise ValueError(
        "Dataset must contain both fraud and legitimate transactions."
    )

# ==========================================
# 3. PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

results = []
trained_models = {}

best_model = None
best_model_name = None
best_f1 = -1
best_metrics = None

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    try:
        roc_auc = roc_auc_score(y_test, probabilities)
    except ValueError:
        roc_auc = 0.0

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    result = {
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "ROC AUC": round(roc_auc, 4),
        "True Negative": int(tn),
        "False Positive": int(fp),
        "False Negative": int(fn),
        "True Positive": int(tp)
    }

    results.append(result)
    trained_models[model_name] = pipeline

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")
    print("ROC AUC  :", round(roc_auc, 4))

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = model_name

        best_metrics = {
            **result,
            "confusion_matrix": matrix.tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )
        }

# ==========================================
# 7. SAVE MODEL COMPARISON
# ==========================================

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="F1 Score",
    ascending=False
)

comparison_df.to_csv(
    MODEL_COMPARISON_FILE,
    index=False
)

# ==========================================
# 8. SAVE BEST MODEL
# ==========================================

joblib.dump(best_model, MODEL_FILE)

# ==========================================
# 9. SAVE MODEL INFORMATION
# ==========================================

model_info = {
    "model_name": best_model_name,
    "target": target,
    "features": features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "dataset_type": "Synthetic educational dataset",
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "total_records": int(len(df)),
    "fraud_records": int(y.sum()),
    "legitimate_records": int((y == 0).sum()),
    "metrics": best_metrics
}

with open(MODEL_INFO_FILE, "w", encoding="utf-8") as file:
    json.dump(model_info, file, indent=4)

# ==========================================
# 10. FINAL REPORT
# ==========================================

print("\n======================================")
print(" SECUREBANK AI MODEL TRAINING COMPLETE")
print("======================================")

print("Selected model:", best_model_name)
print("Best F1 Score:", round(best_f1 * 100, 2), "%")

print("\nModel comparison:")
print(comparison_df.to_string(index=False))

print("\nSaved files:")
print("1.", MODEL_FILE)
print("2.", MODEL_COMPARISON_FILE)
print("3.", MODEL_INFO_FILE)

print("\nNext step: python app.py")