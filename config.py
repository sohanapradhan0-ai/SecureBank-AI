
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

HISTORY_FILE = os.path.join(BASE_DIR, "transaction_history.csv")

MODEL_FILE = os.path.join(MODEL_DIR, "fraud_model.pkl")
MODEL_INFO_FILE = os.path.join(MODEL_DIR, "model_info.json")
MODEL_COMPARISON_FILE = os.path.join(MODEL_DIR, "model_comparison.csv")

CLEANED_DATA_FILE = os.path.join(DATASET_DIR, "cleaned_transactions.csv")

SECRET_KEY = os.environ.get(
    "FLASK_SECRET_KEY",
    "securebank-development-key-change-before-deployment"
)

for folder in [DATASET_DIR, MODEL_DIR, GRAPH_DIR, EXPORT_DIR]:
    os.makedirs(folder, exist_ok=True)
