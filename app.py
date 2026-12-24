
import os
import json
import uuid
from datetime import datetime

import joblib
import pandas as pd
from flask import jsonify

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Preformatted
)
from xml.sax.saxutils import escape

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

groq_client = (
    Groq(api_key=GROQ_API_KEY)
    if GROQ_API_KEY
    else None
)

GROQ_MODEL = "openai/gpt-oss-20b"


# =========================================================
# AI INVESTIGATION REPORT STORAGE
# =========================================================


AI_REPORTS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ai_investigations.json"
)


def load_ai_reports():

    if not os.path.exists(AI_REPORTS_FILE):
        return []

    try:
        with open(
            AI_REPORTS_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return []


def save_ai_report(report):

    reports = load_ai_reports()
    reports.append(report)

    with open(
        AI_REPORTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            reports,
            file,
            indent=4,
            ensure_ascii=False
        )


# =========================================================
# INVESTIGATION CASE MANAGEMENT STORAGE
# =========================================================

INVESTIGATION_CASES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "investigation_cases.json"
)

ALLOWED_CASE_STATUSES = [
    "Open", "Under Investigation", "Resolved", "Escalated"
]

EVIDENCE_ITEMS = {
    "transaction_reviewed": "Transaction records reviewed",
    "customer_verified": "Customer identity verified",
    "device_checked": "Device information checked",
    "location_checked": "Transaction location verified",
    "supporting_documents": "Supporting documents collected",
    "escalation_reviewed": "Escalation requirements reviewed"
}


def load_investigation_cases():
    if not os.path.exists(INVESTIGATION_CASES_FILE):
        return {}
    try:
        with open(INVESTIGATION_CASES_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        app.logger.exception("Could not read investigation case storage")
        return {}


def save_investigation_cases(cases):
    temp_file = INVESTIGATION_CASES_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(cases, file, indent=4, ensure_ascii=False)
    os.replace(temp_file, INVESTIGATION_CASES_FILE)


def create_investigation_case(transaction_id):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "case_id": "CASE-" + uuid.uuid4().hex[:10].upper(),
        "transaction_id": str(transaction_id),
        "case_status": "Open",
        "investigator": "",
        "notes": "",
        "evidence": {key: False for key in EVIDENCE_ITEMS},
        "created_at": now,
        "updated_at": now,
        "report_ids": []
    }


def get_investigation_case(transaction_id, create=True):
    transaction_id = str(transaction_id).strip()
    cases = load_investigation_cases()
    case = cases.get(transaction_id)
    if case is None and create:
        case = create_investigation_case(transaction_id)
        cases[transaction_id] = case
        save_investigation_cases(cases)
    if case is None:
        return None
    case.setdefault("case_id", "CASE-" + uuid.uuid4().hex[:10].upper())
    case.setdefault("case_status", "Open")
    case.setdefault("investigator", "")
    case.setdefault("notes", "")
    case.setdefault("evidence", {})
    for key in EVIDENCE_ITEMS:
        case["evidence"].setdefault(key, False)
    case.setdefault("report_ids", [])
    return case


def update_case_report_link(transaction_id, report_id):
    cases = load_investigation_cases()
    case = cases.get(str(transaction_id)) or create_investigation_case(transaction_id)
    report_ids = case.setdefault("report_ids", [])
    if report_id not in report_ids:
        report_ids.append(report_id)
    case["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cases[str(transaction_id)] = case
    save_investigation_cases(cases)
    return case



from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_file, jsonify, abort
)

from config import (
    BASE_DIR,
    HISTORY_FILE,
    MODEL_FILE,
    MODEL_INFO_FILE,
    MODEL_COMPARISON_FILE,
    SECRET_KEY
)


# =========================================================
# 1. FLASK CONFIGURATION
# =========================================================

app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

EXPORT_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


# =========================================================
# 2. DATABASE / HISTORY CONFIGURATION
# =========================================================

HISTORY_COLUMNS = [
    "transaction_id",
    "customer_id",
    "amount",
    "transaction_type",
    "device_type",
    "location",
    "transaction_hour",
    "account_balance",
    "previous_amount",
    "transaction_frequency",
    "is_new_device",
    "is_new_location",
    "fraud_probability",
    "risk_score",
    "risk_level",
    "prediction",
    "reasons",
    "case_status",
    "created_at"
]

FEATURE_COLUMNS = [
    "amount",
    "transaction_hour",
    "account_balance",
    "previous_amount",
    "transaction_frequency",
    "is_new_device",
    "is_new_location",
    "transaction_type",
    "device_type",
    "location"
]


# =========================================================
# 3. LOAD AI MODEL
# =========================================================

model = None
model_error = None
model_info = {}

try:
    if os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
    else:
        model_error = (
            "AI model not found. Run python train_model.py first."
        )

except Exception as error:
    model_error = str(error)


try:
    if os.path.exists(MODEL_INFO_FILE):
        with open(
            MODEL_INFO_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            model_info = json.load(file)

except Exception as error:
    model_info = {}
    print("Model information warning:", error)


# =========================================================
# 4. HISTORY MANAGEMENT
# =========================================================

def read_history():

    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    try:
        df = pd.read_csv(HISTORY_FILE)

        for column in HISTORY_COLUMNS:
            if column not in df.columns:
                df[column] = ""

        return df[HISTORY_COLUMNS]

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError
    ):
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(df):

    df = df.copy()

    for column in HISTORY_COLUMNS:
        if column not in df.columns:
            df[column] = ""

    df = df[HISTORY_COLUMNS]

    temp_file = HISTORY_FILE + ".tmp"

    df.to_csv(temp_file, index=False)

    os.replace(temp_file, HISTORY_FILE)


def add_transaction(record):

    df = read_history()

    new_record = pd.DataFrame([record])

    df = pd.concat(
        [df, new_record],
        ignore_index=True
    )

    save_history(df)


def get_transaction(transaction_id):

    df = read_history()

    if df.empty:
        return None

    matches = df[
        df["transaction_id"].astype(str)
        == str(transaction_id)
    ]

    if matches.empty:
        return None

    return matches.iloc[0].to_dict()


def is_fraud_prediction(value):

    value = str(value).upper()

    return (
        "FRAUD" in value
        and "LEGITIMATE" not in value
    )


# =========================================================
# 5. INPUT VALIDATION
# =========================================================

def get_transaction_input(data):

    try:
        amount = float(data.get("amount", 0))
        account_balance = float(
            data.get("account_balance", 0)
        )
        previous_amount = float(
            data.get("previous_amount", 0)
        )

        transaction_hour = int(
            data.get("transaction_hour", 0)
        )

        transaction_frequency = int(
            data.get("transaction_frequency", 1)
        )

    except (ValueError, TypeError):
        raise ValueError(
            "Please enter valid numeric transaction values."
        )

    if amount <= 0:
        raise ValueError(
            "Transaction amount must be greater than zero."
        )

    if account_balance < 0:
        raise ValueError(
            "Account balance cannot be negative."
        )

    if previous_amount < 0:
        raise ValueError(
            "Previous transaction amount cannot be negative."
        )

    if not 0 <= transaction_hour <= 23:
        raise ValueError(
            "Transaction hour must be between 0 and 23."
        )

    if transaction_frequency < 1:
        raise ValueError(
            "Transaction frequency must be at least 1."
        )

    transaction_type = str(
        data.get("transaction_type", "UPI")
    ).strip().upper()

    raw_device = str(
        data.get("device_type", "Mobile")
    ).strip().lower()

    device_map = {
        "mobile": "Mobile",
        "desktop": "Desktop",
        "atm": "ATM"
    }

    device_type = device_map.get(raw_device, "")

    location = str(
        data.get("location", "Bhubaneswar")
    ).strip()

    allowed_types = [
        "UPI", "ATM", "NEFT", "IMPS", "CARD"
    ]

    if transaction_type not in allowed_types:
        raise ValueError(
            "Invalid transaction type."
        )

    if not device_type:
        raise ValueError(
            "Invalid device type."
        )

    if not location or len(location) > 80:
        raise ValueError(
            "Please enter a valid location."
        )

    new_device_value = str(
        data.get("is_new_device", "No")
    ).strip().lower()

    new_location_value = str(
        data.get("is_new_location", "No")
    ).strip().lower()

    is_new_device = int(
        new_device_value in ["yes", "1", "true", "on"]
    )

    is_new_location = int(
        new_location_value in ["yes", "1", "true", "on"]
    )

    return {
        "amount": amount,
        "transaction_type": transaction_type,
        "device_type": device_type,
        "location": location,
        "transaction_hour": transaction_hour,
        "account_balance": account_balance,
        "previous_amount": previous_amount,
        "transaction_frequency": transaction_frequency,
        "is_new_device": is_new_device,
        "is_new_location": is_new_location
    }


# =========================================================
# 6. FRAUD EXPLANATION ENGINE
# =========================================================

def explain_risk(data):

    reasons = []

    if data["amount"] > 100000:
        reasons.append(
            "Unusually high transaction amount"
        )

    if data["amount"] > data["account_balance"]:
        reasons.append(
            "Transaction amount exceeds available balance"
        )

    if data["transaction_hour"] <= 4:
        reasons.append(
            "Transaction occurred during late-night hours"
        )

    if data["transaction_frequency"] >= 10:
        reasons.append(
            "High transaction frequency detected"
        )

    if data["is_new_device"] == 1:
        reasons.append(
            "Transaction initiated from a new device"
        )

    if data["is_new_location"] == 1:
        reasons.append(
            "Transaction initiated from a new location"
        )

    if (
        data["previous_amount"] > 0
        and data["amount"] > data["previous_amount"] * 3
    ):
        reasons.append(
            "Transaction amount is much higher than previous activity"
        )

    if not reasons:
        reasons.append(
            "No major rule-based risk signals detected"
        )

    return reasons

# =========================================================
# EXPLAINABLE AI - RISK SIGNAL BREAKDOWN
# =========================================================

def build_explainability(transaction):

    factors = []

    def to_float(value, default=0):
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    def is_true(value):
        return str(value).strip().lower() in (
            "1", "true", "yes", "y"
        )

    amount = to_float(transaction.get("amount"))
    balance = to_float(transaction.get("account_balance"))
    previous_amount = to_float(
        transaction.get("previous_amount")
    )
    frequency = to_float(
        transaction.get("transaction_frequency")
    )
    hour = to_float(transaction.get("transaction_hour"))

    new_device = is_true(
        transaction.get("is_new_device", 0)
    )

    new_location = is_true(
        transaction.get("is_new_location", 0)
    )

    # 1. High transaction amount
    if amount >= 50000:
        factors.append({
            "title": "High Transaction Amount",
            "description": (
                f"Transaction amount is ₹{amount:,.2f}, "
                "which is relatively high."
            ),
            "severity": "High"
        })

    # 2. Low account balance
    if amount > 0 and balance < amount:
        factors.append({
            "title": "Insufficient Account Balance",
            "description": (
                "Transaction amount is greater than "
                "the available account balance."
            ),
            "severity": "High"
        })

    # 3. Amount deviation
    if previous_amount > 0 and amount > previous_amount * 2:
        factors.append({
            "title": "Unusual Amount Deviation",
            "description": (
                "Current transaction is more than twice "
                "the previous transaction amount."
            ),
            "severity": "Medium"
        })

    # 4. New device
    if new_device:
        factors.append({
            "title": "New Device Detected",
            "description": (
                "Transaction was initiated using a "
                "device not previously recognized."
            ),
            "severity": "High"
        })

    # 5. New location
    if new_location:
        factors.append({
            "title": "New Location Detected",
            "description": (
                "Transaction originated from a "
                "new or unfamiliar location."
            ),
            "severity": "High"
        })

    # 6. Unusual transaction hour
    if hour < 5 or hour >= 23:
        factors.append({
            "title": "Unusual Transaction Time",
            "description": (
                f"Transaction occurred at hour {int(hour)}."
            ),
            "severity": "Medium"
        })

    # 7. High transaction frequency
    if frequency >= 10:
        factors.append({
            "title": "High Transaction Frequency",
            "description": (
                f"{int(frequency)} transactions detected "
                "within the recorded frequency window."
            ),
            "severity": "Medium"
        })

    if not factors:
        factors.append({
            "title": "No Major Rule-Based Risk Signals",
            "description": (
                "The configured rule checks did not identify "
                "any major risk signals."
            ),
            "severity": "Low"
        })

    return factors

# =========================================================
# 7. RISK SCORING
# =========================================================

def calculate_risk(probability):

    score = int(
        round(float(probability) * 100)
    )

    score = max(0, min(100, score))

    if score >= 80:
        level = "CRITICAL"

    elif score >= 60:
        level = "HIGH"

    elif score >= 35:
        level = "MEDIUM"

    else:
        level = "LOW"

    return score, level


# =========================================================
# 8. MACHINE LEARNING PREDICTION
# =========================================================

def predict_transaction(data):

    if model is None:
        raise RuntimeError(
            model_error or
            "AI model is unavailable. Train the model first."
        )

    input_df = pd.DataFrame([
        {
            column: data[column]
            for column in FEATURE_COLUMNS
        }
    ])

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.classes_)

    if 1 not in classes:
        raise RuntimeError(
            "The trained model does not contain a fraud class."
        )

    fraud_index = classes.index(1)

    fraud_probability = float(
        probabilities[fraud_index]
    )

    prediction_value = int(
        model.predict(input_df)[0]
    )

    reasons = explain_risk(data)

    risk_score, risk_level = calculate_risk(
        fraud_probability
    )

    prediction = (
        "FRAUD ALERT"
        if prediction_value == 1
        else "LEGITIMATE TRANSACTION"
    )

    return {
        "prediction": prediction,
        "prediction_value": prediction_value,
        "fraud_probability": round(
            fraud_probability * 100, 2
        ),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "reasons": reasons
    }


# =========================================================
# 9. DASHBOARD STATISTICS
# =========================================================

def get_dashboard_stats():

    df = read_history()

    if df.empty:

        return {
            "total_transactions": 0,
            "fraud_count": 0,
            "legitimate_count": 0,
            "fraud_rate": 0,
            "total_amount": 0,
            "fraud_amount": 0,
            "avg_risk_score": 0,
            "high_risk_count": 0,
            "critical_risk_count": 0,
            "recent_transactions": []
        }

    fraud_mask = df["prediction"].apply(
        is_fraud_prediction
    )

    fraud_df = df[fraud_mask]
    legitimate_df = df[~fraud_mask]

    amount_series = pd.to_numeric(
        df["amount"],
        errors="coerce"
    ).fillna(0)

    fraud_amount_series = pd.to_numeric(
        fraud_df["amount"],
        errors="coerce"
    ).fillna(0)

    risk_series = pd.to_numeric(
        df["risk_score"],
        errors="coerce"
    ).fillna(0)

    risk_levels = df["risk_level"].astype(str).str.upper()

    return {
        "total_transactions": int(len(df)),

        "fraud_count": int(len(fraud_df)),

        "legitimate_count": int(len(legitimate_df)),

        "fraud_rate": round(
            len(fraud_df) / len(df) * 100,
            2
        ),

        "total_amount": round(
            float(amount_series.sum()),
            2
        ),

        "fraud_amount": round(
            float(fraud_amount_series.sum()),
            2
        ),

        "avg_risk_score": round(
            float(risk_series.mean()),
            2
        ),

        "high_risk_count": int(
            risk_levels.isin(
                ["HIGH", "CRITICAL"]
            ).sum()
        ),

        "critical_risk_count": int(
            risk_levels.eq("CRITICAL").sum()
        ),

        "recent_transactions": (
            df.tail(8)
            .iloc[::-1]
            .to_dict("records")
        )
    }


# =========================================================
# GROQ AI - FRAUD INVESTIGATION ASSISTANT
# =========================================================

def generate_ai_investigation(transaction, question=None):

    if groq_client is None:
        raise RuntimeError(
            "Groq API key not configured. Check your .env file."
        )

    transaction_context = {
        "transaction_id": str(
            transaction.get("transaction_id", "")
        ),
        "customer_id": str(
            transaction.get("customer_id", "")
        ),
        "amount": str(transaction.get("amount", "")),
        "transaction_type": str(
            transaction.get("transaction_type", "")
        ),
        "device_type": str(
            transaction.get("device_type", "")
        ),
        "location": str(transaction.get("location", "")),
        "transaction_hour": str(
            transaction.get("transaction_hour", "")
        ),
        "account_balance": str(
            transaction.get("account_balance", "")
        ),
        "previous_amount": str(
            transaction.get("previous_amount", "")
        ),
        "transaction_frequency": str(
            transaction.get("transaction_frequency", "")
        ),
        "new_device": str(
            transaction.get("is_new_device", "")
        ),
        "new_location": str(
            transaction.get("is_new_location", "")
        ),
        "ml_prediction": str(
            transaction.get("prediction", "")
        ),
        "fraud_probability": str(
            transaction.get("fraud_probability", "")
        ),
        "risk_score": str(
            transaction.get("risk_score", "")
        ),
        "risk_level": str(
            transaction.get("risk_level", "")
        ),
        "rule_based_reasons": str(
            transaction.get("reasons", "")
        ),
        "case_status": str(
            transaction.get("case_status", "")
        )
    }

    system_prompt = """
You are SecureBank AI, a professional banking fraud
investigation assistant.

Analyse the supplied transaction information.

Your responsibilities:
1. Explain the transaction risk in simple language.
2. Identify suspicious indicators from the supplied data.
3. Explain why each indicator may matter.
4. Recommend practical investigation steps.
5. Suggest what evidence an investigator should verify.
6. Mention information that is missing or uncertain.

Important rules:
- Never claim that a transaction is definitely fraudulent.
- ML predictions and risk scores are model outputs, not proof.
- Do not invent transaction details or evidence.
- Clearly distinguish observed data from assumptions.
- Never recommend automatically blocking a customer.
- Recommend human verification before taking action.
- Keep the answer structured and professional.
"""

    user_prompt = f"""
TRANSACTION INFORMATION:

{json.dumps(transaction_context, indent=2)}

INVESTIGATOR QUESTION:

{question or "Perform a complete fraud investigation analysis of this transaction."}

Provide your response with these headings:

1. Investigation Summary
2. Risk Indicators
3. Why These Indicators Matter
4. Recommended Investigation Steps
5. Evidence to Verify
6. Final Assessment and Limitations
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1200
    )

    return response.choices[0].message.content

# =========================================================
# AI INVESTIGATION PAGE
# =========================================================

@app.route("/ai-investigation")
def ai_investigation_page():

    df = read_history()

    transactions = []

    if not df.empty:

        df = df.sort_values(
            by="created_at",
            ascending=False
        )

        transactions = df.head(100).to_dict(
            orient="records"
        )

    return render_template(
        "ai_investigation.html",
        transactions=transactions,
        groq_ready=groq_client is not None
    )

# =========================================================
# AI INVESTIGATION API
# =========================================================

@app.route(
    "/api/ai-investigation",
    methods=["POST"]
)
def ai_investigation_api():

    try:

        if groq_client is None:
            return jsonify({
                "success": False,
                "error": (
                    "Groq API key is missing. "
                    "Please configure GROQ_API_KEY in .env."
                )
            }), 503

        payload = request.get_json(silent=True) or {}

        transaction_id = str(
            payload.get("transaction_id", "")
        ).strip()

        question = str(
            payload.get("question", "")
        ).strip()

        if not transaction_id:
            return jsonify({
                "success": False,
                "error": "Please provide a transaction ID."
            }), 400

        if len(question) > 1500:
            return jsonify({
                "success": False,
                "error": "Question is too long. Maximum 1500 characters."
            }), 400

        transaction = get_transaction(transaction_id)

        if transaction is None:
            return jsonify({
                "success": False,
                "error": "Transaction not found in SecureBank AI history."
            }), 404

        
        
        # Generate AI investigation
        answer = generate_ai_investigation(
            transaction,
            question
        )

        # Save AI investigation report
        report = {
            "report_id": str(uuid.uuid4()),
            "transaction_id": transaction_id,
            "created_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "amount": str(transaction.get("amount", "")),
            "risk_level": str(transaction.get("risk_level", "")),
            "prediction": str(transaction.get("prediction", "")),
            "question": question,
            "answer": answer
        }

        case = update_case_report_link(
            transaction_id,
            report["report_id"]
        )
        report["case_id"] = case["case_id"]
        save_ai_report(report)

        return jsonify({
            "success": True,
            "transaction_id": transaction_id,
            "report_id": report["report_id"],
            "case_id": case["case_id"],
            "answer": answer,
            "disclaimer": (
                "AI-generated investigation assistance only. "
                "Verify all findings before taking action."
            )
        })

    except Exception as error:

        app.logger.exception(
            "Groq AI investigation failed"
        )

        return jsonify({
            "success": False,
            "error": str(error)
        }), 502


# =========================================================
# INVESTIGATION CASE MANAGEMENT API
# =========================================================

@app.route("/api/investigation-case/<transaction_id>", methods=["GET", "POST"])
def investigation_case_api(transaction_id):
    transaction_id = str(transaction_id).strip()
    if not transaction_id:
        return jsonify({"success": False, "error": "Invalid transaction ID."}), 400

    if get_transaction(transaction_id) is None:
        return jsonify({"success": False, "error": "Transaction not found."}), 404

    if request.method == "GET":
        case = get_investigation_case(transaction_id)
        return jsonify({
            "success": True,
            "case": case,
            "evidence_items": EVIDENCE_ITEMS
        })

    payload = request.get_json(silent=True) or {}
    status = str(payload.get("case_status", "Open")).strip()
    investigator = str(payload.get("investigator", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    evidence_payload = payload.get("evidence", {})

    if status not in ALLOWED_CASE_STATUSES:
        return jsonify({"success": False, "error": "Invalid case status."}), 400
    if len(investigator) > 100:
        return jsonify({"success": False, "error": "Investigator name is too long."}), 400
    if len(notes) > 5000:
        return jsonify({"success": False, "error": "Notes cannot exceed 5000 characters."}), 400
    if not isinstance(evidence_payload, dict):
        return jsonify({"success": False, "error": "Invalid evidence checklist."}), 400

    cases = load_investigation_cases()
    case = cases.get(transaction_id) or create_investigation_case(transaction_id)
    old_evidence = case.get("evidence", {})
    case["case_status"] = status
    case["investigator"] = investigator
    case["notes"] = notes
    case["evidence"] = {
        key: evidence_payload.get(key, old_evidence.get(key, False)) is True
        for key in EVIDENCE_ITEMS
    }
    case["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cases[transaction_id] = case
    save_investigation_cases(cases)

    # Keep the existing CSV transaction status in sync with case tracking.
    df = read_history()
    if not df.empty:
        mask = df["transaction_id"].astype(str) == transaction_id
        if mask.any():
            df.loc[mask, "case_status"] = status
            save_history(df)

    return jsonify({
        "success": True,
        "message": "Investigation case saved successfully.",
        "case": case
    })

# =========================================================
# 10. HOME PAGE
# =========================================================

@app.route("/")
def home():

    stats = get_dashboard_stats()

    return render_template(
        "index.html",
        stats=stats,
        dashboard=stats,
        model_loaded=model is not None,
        model_error=model_error
    )


# =========================================================
# 11. ADVANCED DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():

    stats = get_dashboard_stats()

    return render_template(
        "dashboard.html",
        stats=stats,
        dashboard=stats,
        recent_transactions=stats[
            "recent_transactions"
        ]
    )


# =========================================================
# 12. FRAUD PREDICTION
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        payload = request.get_json(silent=True)

        if payload is None:
            payload = request.form

        data = get_transaction_input(payload)

        result = predict_transaction(data)

        transaction_id = (
            "TXN-" + uuid.uuid4().hex[:10].upper()
        )

        customer_id = str(
            payload.get(
                "customer_id",
                "DEMO-CUSTOMER"
            )
        ).strip()

        if not customer_id or len(customer_id) > 50:
            raise ValueError(
                "Please enter a valid customer ID."
            )

        record = {
            "transaction_id": transaction_id,
            "customer_id": customer_id,
            **data,
            "fraud_probability": result[
                "fraud_probability"
            ],
            "risk_score": result["risk_score"],
            "risk_level": result["risk_level"],
            "prediction": result["prediction"],
            "reasons": " | ".join(
                result["reasons"]
            ),
            "case_status": (
                "Open"
                if result["prediction_value"] == 1
                else "Not Required"
            ),
            "created_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        add_transaction(record)

        result["transaction_id"] = transaction_id
        result["transaction"] = record

        if request.is_json:

            return jsonify({
                "success": True,
                **result
            })

        return render_template(
            "index.html",
            prediction=result["prediction"],
            fraud_probability=result[
                "fraud_probability"
            ],
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            reasons=result["reasons"],
            transaction_id=transaction_id,
            result=result,
            stats=get_dashboard_stats(),
            model_loaded=True
        )

    except (ValueError, TypeError) as error:

        if request.is_json:
            return jsonify({
                "success": False,
                "error": str(error)
            }), 400

        flash(str(error), "danger")

        return redirect(url_for("home"))

    except Exception as error:

        app.logger.exception(
            "Transaction prediction failed"
        )

        if request.is_json:
            return jsonify({
                "success": False,
                "error": str(error)
            }), 500

        flash(
            "Prediction failed: " + str(error),
            "danger"
        )

        return redirect(url_for("home"))


# =========================================================
# 13. TRANSACTION HISTORY
# =========================================================

@app.route("/history")
def history():

    df = read_history()

    search = request.args.get(
        "search", ""
    ).strip()

    location_filter = request.args.get(
        "location", ""
    ).strip()

    type_filter = request.args.get(
        "type", ""
    ).strip()

    status_filter = request.args.get(
        "status", ""
    ).strip()

    risk_filter = request.args.get(
        "risk", ""
    ).strip()

    if not df.empty:

        if search:

            mask = (
                df["transaction_id"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
                |
                df["customer_id"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
            )

            df = df[mask]

        if location_filter:

            df = df[
                df["location"].astype(str)
                == location_filter
            ]

        if type_filter:

            df = df[
                df["transaction_type"].astype(str)
                == type_filter
            ]

        if status_filter == "Fraud":

            df = df[
                df["prediction"].apply(
                    is_fraud_prediction
                )
            ]

        elif status_filter == "Legitimate":

            df = df[
                ~df["prediction"].apply(
                    is_fraud_prediction
                )
            ]

        if risk_filter:

            df = df[
                df["risk_level"].astype(str).str.upper()
                == risk_filter.upper()
            ]

    transactions = (
        df.iloc[::-1].to_dict("records")
        if not df.empty else []
    )

    all_history = read_history()

    locations = (
        sorted(
            all_history["location"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if not all_history.empty
        else []
    )

    return render_template(
        "history.html",
        transactions=transactions,
        history=transactions,
        locations=locations,
        search=search,
        selected_location=location_filter,
        selected_type=type_filter,
        selected_status=status_filter,
        selected_risk=risk_filter
    )


# =========================================================
# 14. TRANSACTION DETAILS
# =========================================================

@app.route("/transaction/<transaction_id>")
def transaction_details(transaction_id):

    transaction = get_transaction(
        transaction_id
    )

    if transaction is None:
        abort(404)

    reasons = str(
        transaction.get("reasons", "")
    ).split(" | ")
    explainability = build_explainability(transaction)

    return render_template(
        "transaction_details.html",
        explainability=explainability,
        transaction=transaction,
        reasons=reasons
    )


# =========================================================
# 15. FRAUD ALERT CENTER
# =========================================================

@app.route("/alerts")
def alerts():

    df = read_history()

    if not df.empty:

        fraud_mask = df["prediction"].apply(
            is_fraud_prediction
        )

        df = df[fraud_mask]

        df = df[
            df["risk_level"].astype(str).str.upper().isin(
                ["HIGH", "CRITICAL"]
            )
        ]

    alert_records = (
        df.iloc[::-1].to_dict("records")
        if not df.empty else []
    )

    return render_template(
        "alerts.html",
        alerts=alert_records,
        transactions=alert_records
    )



# ==========================================
# FRAUD INVESTIGATION CENTER
# ==========================================

@app.route("/investigation-center")
def investigation_center():

    df = read_history()

    cases = []

    if not df.empty and "prediction" in df.columns and "risk_level" in df.columns:

        df = df.copy()

        # Only flagged fraud transactions with HIGH or CRITICAL risk
        fraud_mask = df["prediction"].apply(is_fraud_prediction)

        risk_mask = (
            df["risk_level"]
            .fillna("")
            .astype(str)
            .str.upper()
            .isin(["HIGH", "CRITICAL"])
        )

        cases_df = df[fraud_mask & risk_mask].copy()

        # Ensure case status exists
        if "case_status" not in cases_df.columns:
            cases_df["case_status"] = "Open"

        cases_df["case_status"] = (
            cases_df["case_status"]
            .fillna("Open")
            .astype(str)
            .str.strip()
            .replace("", "Open")
        )

        if "created_at" in cases_df.columns:
            cases_df = cases_df.sort_values(
                by="created_at",
                ascending=False
            )

        cases = cases_df.to_dict(orient="records")

    # Investigation status counts
    total_cases = len(cases)

    open_cases = sum(
        1 for case in cases
        if str(case.get("case_status", "Open")).lower() == "open"
    )

    investigating_cases = sum(
        1 for case in cases
        if str(case.get("case_status", "")).lower() == "under investigation"
    )

    resolved_cases = sum(
        1 for case in cases
        if str(case.get("case_status", "")).lower() == "resolved"
    )

    escalated_cases = sum(
        1 for case in cases
        if str(case.get("case_status", "")).lower() == "escalated"
    )

    return render_template(
        "investigation.html",
        cases=cases,
        total_cases=total_cases,
        open_cases=open_cases,
        investigating_cases=investigating_cases,
        resolved_cases=resolved_cases,
        escalated_cases=escalated_cases
    )


# =========================================================
# 16. INVESTIGATION STATUS
# =========================================================

@app.route(
    "/investigation/<transaction_id>",
    methods=["POST"]
)
def update_investigation(transaction_id):

    df = read_history()

    if df.empty:
        abort(404)

    mask = (
        df["transaction_id"].astype(str)
        == str(transaction_id)
    )

    if not mask.any():
        abort(404)

    status = str(
        request.form.get(
            "case_status", ""
        )
    ).strip()

    allowed_statuses = [
        "Open",
        "Under Investigation",
        "Resolved",
        "Escalated"
    ]

    if status not in allowed_statuses:

        flash(
            "Invalid investigation status.",
            "danger"
        )

        return redirect(
            url_for(
                "transaction_details",
                transaction_id=transaction_id
            )
        )

    df.loc[mask, "case_status"] = status

    save_history(df)

    cases = load_investigation_cases()
    if transaction_id in cases:
        cases[transaction_id]["case_status"] = status
        cases[transaction_id]["updated_at"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        save_investigation_cases(cases)

    flash(
        "Investigation status updated.",
        "success"
    )

    return redirect(
        url_for(
            "transaction_details",
            transaction_id=transaction_id
        )
    )


# ==========================================
# FRAUD ALERT NOTIFICATION API
# ==========================================

@app.route("/api/fraud-notifications")
def fraud_notifications():

    df = read_history()

    notifications = []

    if not df.empty and "prediction" in df.columns and "risk_level" in df.columns:

        df = df.copy()

        fraud_mask = df["prediction"].apply(is_fraud_prediction)

        risk_mask = (
            df["risk_level"]
            .fillna("")
            .astype(str)
            .str.upper()
            .isin(["HIGH", "CRITICAL"])
        )

        alert_df = df[fraud_mask & risk_mask].copy()

        if "created_at" in alert_df.columns:
            alert_df = alert_df.sort_values(
                by="created_at",
                ascending=False
            )

        for _, row in alert_df.head(20).iterrows():

            notifications.append({
                "transaction_id": str(row.get("transaction_id", "N/A")),
                "amount": str(row.get("amount", 0)),
                "risk_level": str(row.get("risk_level", "HIGH")),
                "created_at": str(row.get("created_at", "N/A"))
            })

    return jsonify({
        "success": True,
        "count": len(notifications),
        "notifications": notifications
    })


# =========================================================
# 17. ANALYTICS
# =========================================================

@app.route("/analytics")
def analytics():

    df = read_history()

    analytics_data = {
        "total_transactions": 0,
        "fraud_count": 0,
        "legitimate_count": 0,
        "fraud_rate": 0,
        "avg_fraud_probability": 0,
        "type_labels": [],
        "type_values": [],
        "location_labels": [],
        "location_values": [],
        "hour_labels": [],
        "hour_values": [],
        "risk_labels": [
            "LOW",
            "MEDIUM",
            "HIGH",
            "CRITICAL"
        ],
        "risk_values": [0, 0, 0, 0],
        "amount_labels": [
            "Fraud",
            "Legitimate"
        ],
        "amount_values": [0, 0],
        "fraud_trend_labels": [],
        "fraud_trend_values": []
    }

    if not df.empty:

        fraud_mask = df["prediction"].apply(
            is_fraud_prediction
        )

        fraud_df = df[fraud_mask]
        legitimate_df = df[~fraud_mask]

        analytics_data["total_transactions"] = int(
            len(df)
        )

        analytics_data["fraud_count"] = int(
            len(fraud_df)
        )

        analytics_data["legitimate_count"] = int(
            len(legitimate_df)
        )

        analytics_data["fraud_rate"] = round(
            len(fraud_df) / len(df) * 100,
            2
        )

        probability = pd.to_numeric(
            df["fraud_probability"],
            errors="coerce"
        ).fillna(0)

        analytics_data["avg_fraud_probability"] = round(
            float(probability.mean()),
            2
        )

        type_counts = df[
            "transaction_type"
        ].value_counts()

        analytics_data["type_labels"] = (
            type_counts.index.tolist()
        )

        analytics_data["type_values"] = (
            type_counts.values.tolist()
        )

        location_counts = fraud_df[
            "location"
        ].value_counts()

        analytics_data["location_labels"] = (
            location_counts.index.tolist()
        )

        analytics_data["location_values"] = (
            location_counts.values.tolist()
        )

        hour_values = pd.to_numeric(
            fraud_df["transaction_hour"],
            errors="coerce"
        ).dropna()

        hour_counts = (
            hour_values.astype(int)
            .value_counts()
            .sort_index()
        )

        analytics_data["hour_labels"] = [
            str(hour)
            for hour in hour_counts.index.tolist()
        ]

        analytics_data["hour_values"] = (
            hour_counts.values.tolist()
        )

        risk_counts = (
            df["risk_level"]
            .astype(str)
            .str.upper()
            .value_counts()
        )

        analytics_data["risk_values"] = [
            int(
                risk_counts.get(level, 0)
            )
            for level in analytics_data["risk_labels"]
        ]

        fraud_amount = pd.to_numeric(
            fraud_df["amount"],
            errors="coerce"
        ).fillna(0).mean()

        legitimate_amount = pd.to_numeric(
            legitimate_df["amount"],
            errors="coerce"
        ).fillna(0).mean()

        analytics_data["amount_values"] = [
            round(float(fraud_amount), 2),
            round(float(legitimate_amount), 2)
        ]

        date_values = pd.to_datetime(
            df["created_at"],
            errors="coerce"
        )

        trend_df = pd.DataFrame({
            "date": date_values.dt.date,
            "fraud": fraud_mask.astype(int)
        }).dropna()

        trend = (
            trend_df.groupby("date")["fraud"]
            .sum()
            .tail(14)
        )

        analytics_data["fraud_trend_labels"] = [
            str(day)
            for day in trend.index
        ]

        analytics_data["fraud_trend_values"] = (
            trend.astype(int).tolist()
        )

    return render_template(
        "analytics.html",
        analytics=analytics_data,
        data=analytics_data,
        stats=get_dashboard_stats()
    )


# =========================================================
# 18. MODEL PERFORMANCE
# =========================================================

@app.route("/model-performance")
def model_performance():

    comparison = []

    if os.path.exists(MODEL_COMPARISON_FILE):

        try:
            comparison = pd.read_csv(
                MODEL_COMPARISON_FILE
            ).to_dict("records")

        except Exception as error:
            app.logger.warning(
                "Could not read model comparison: %s",
                error
            )

    current_metrics = model_info.get(
        "metrics", {}
    )

    return render_template(
        "model_performance.html",
        model_info=model_info,
        comparison=comparison,
        current_metrics=current_metrics,
        model_error=model_error,
        model_loaded=model is not None
    )


# =========================================================
# 19. CSV / EXCEL EXPORT
# =========================================================

@app.route("/export/<file_type>")
def export_data(file_type):

    df = read_history()

    if df.empty:

        flash(
            "No transaction records available to export.",
            "warning"
        )

        return redirect(
            url_for("history")
        )

    if file_type.lower() == "csv":

        output_path = os.path.join(
            EXPORT_DIR,
            "securebank_transactions.csv"
        )

        df.to_csv(
            output_path,
            index=False
        )

        return send_file(
            output_path,
            as_attachment=True,
            download_name="securebank_transactions.csv"
        )

    if file_type.lower() in ["excel", "xlsx"]:

        output_path = os.path.join(
            EXPORT_DIR,
            "securebank_transactions.xlsx"
        )

        df.to_excel(
            output_path,
            index=False
        )

        return send_file(
            output_path,
            as_attachment=True,
            download_name="securebank_transactions.xlsx"
        )

    abort(
        400,
        description="Unsupported export format."
    )


# =========================================================
# 20. DASHBOARD API
# =========================================================

@app.route("/api/dashboard")
def dashboard_api():

    return jsonify({
        "success": True,
        "stats": get_dashboard_stats()
    })


# =========================================================
# 21. TRANSACTIONS API
# =========================================================

@app.route("/api/transactions")
def transactions_api():

    df = read_history()

    transactions = (
        df.tail(100)
        .iloc[::-1]
        .to_dict("records")
        if not df.empty else []
    )

    return jsonify({
        "success": True,
        "count": len(df),
        "transactions": transactions
    })


# =========================================================
# 22. HEALTH CHECK API
# =========================================================

@app.route("/health")
def health():

    return jsonify({
        "application": "SecureBank AI",
        "status": "running",
        "model_loaded": model is not None,
        "model_name": model_info.get(
            "model_name",
            "Not available"
        ),
        "model_error": model_error,
        "history_available": os.path.exists(
            HISTORY_FILE
        )
    })


# =========================================================
# 23. FAVICON
# =========================================================

@app.route("/favicon.ico")
def favicon():
    # No favicon file is required for this project.
    return "", 204


# =========================================================
# 24. ERROR HANDLERS
# =========================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        "404.html"
    ), 404


@app.errorhandler(413)
def file_too_large(error):

    return (
        "Request too large. Maximum allowed size is 5 MB.",
        413
    )


@app.route("/api/live-monitoring")
def live_monitoring():
    try:
        df = read_history()

        if df.empty:
            return jsonify({
                "success": True,
                "total_transactions": 0,
                "fraud_count": 0,
                "high_risk_count": 0,
                "transactions": []
            })

        df = df.copy()

        # Latest transactions first
        if "created_at" in df.columns:
            df = df.sort_values(
                by="created_at",
                ascending=False
            )

        transactions = []

        for _, row in df.head(50).iterrows():

            try:
                amount = float(row.get("amount", 0) or 0)
            except (ValueError, TypeError):
                amount = 0

            try:
                risk_score = float(
                    row.get("risk_score", 0) or 0
                )
            except (ValueError, TypeError):
                risk_score = 0

            prediction = str(
                row.get("prediction", "Unknown")
            )

            risk_level = str(
                row.get("risk_level", "LOW")
            ).upper()

            transactions.append({
                "transaction_id": str(
                    row.get("transaction_id", "")
                ),
                "customer_id": str(
                    row.get("customer_id", "")
                ),
                "amount": amount,
                "location": str(
                    row.get("location", "Unknown")
                ),
                "transaction_type": str(
                    row.get("transaction_type", "Unknown")
                ),
                "prediction": prediction,
                "risk_level": risk_level,
                "risk_score": risk_score,
                "case_status": str(
                    row.get("case_status", "Open")
                ),
                "created_at": str(
                    row.get("created_at", "")
                )
            })

        fraud_count = sum(
            1 for _, row in df.iterrows()
            if is_fraud_prediction(row.get("prediction", ""))
        )

        high_risk_count = sum(
            1 for _, row in df.iterrows()
            if str(row.get("risk_level", "")).upper()
            in ["HIGH", "CRITICAL"]
        )

        return jsonify({
            "success": True,
            "total_transactions": int(len(df)),
            "fraud_count": int(fraud_count),
            "high_risk_count": int(high_risk_count),
            "transactions": transactions
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/live-monitoring", methods=["GET"])
def live_monitoring_page():
    return render_template("live_monitoring.html")


# =========================================================
# 25. GLOBAL FRAUD MAP
# =========================================================

GLOBAL_LOCATION_COORDS = {
    # India
    "bhubaneswar": (20.2961, 85.8245),
    "cuttack": (20.4625, 85.8830),
    "delhi": (28.6139, 77.2090),
    "new delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777),
    "pune": (18.5204, 73.8567),
    "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "lucknow": (26.8467, 80.9462),
    "jaipur": (26.9124, 75.7873),
    "ahmedabad": (23.0225, 72.5714),
    "surat": (21.1702, 72.8311),
    "patna": (25.5941, 85.1376),
    "ranchi": (23.3441, 85.3096),
    "indore": (22.7196, 75.8577),
    "nagpur": (21.1458, 79.0882),
    "kochi": (9.9312, 76.2673),
    "visakhapatnam": (17.6868, 83.2185),
    "guwahati": (26.1445, 91.7362),
    "rajasthan": (26.9124, 75.7873),
    "nimapara": (20.0586, 86.0047),

    # International cities
    "london": (51.5072, -0.1276),
    "new york": (40.7128, -74.0060),
    "los angeles": (34.0522, -118.2437),
    "san francisco": (37.7749, -122.4194),
    "chicago": (41.8781, -87.6298),
    "toronto": (43.6532, -79.3832),
    "dubai": (25.2048, 55.2708),
    "singapore": (1.3521, 103.8198),
    "sydney": (-33.8688, 151.2093),
    "melbourne": (-37.8136, 144.9631),
    "tokyo": (35.6762, 139.6503),
    "hong kong": (22.3193, 114.1694),
    "paris": (48.8566, 2.3522),
    "berlin": (52.5200, 13.4050),
    "moscow": (55.7558, 37.6173),
    "cape town": (-33.9249, 18.4241),
    "johannesburg": (-26.2041, 28.0473),
    "bangkok": (13.7563, 100.5018),
    "kuala lumpur": (3.1390, 101.6869)
}


def resolve_map_coordinates(location):

    if not location:
        return None

    location = str(location).strip()

    # Allow manually supplied coordinates: "latitude, longitude"
    try:
        parts = location.split(",")

        if len(parts) == 2:
            lat = float(parts[0].strip())
            lon = float(parts[1].strip())

            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon

    except (ValueError, TypeError):
        pass

    normalized = location.lower().strip()

    if normalized in GLOBAL_LOCATION_COORDS:
        return GLOBAL_LOCATION_COORDS[normalized]

    # Handle values like "Bhubaneswar, Odisha, India"
    for part in normalized.split(","):
        part = part.strip()

        if part in GLOBAL_LOCATION_COORDS:
            return GLOBAL_LOCATION_COORDS[part]

    return None


@app.route("/global-fraud-map")
def global_fraud_map():

    return render_template("global_fraud_map.html")


@app.route("/api/global-fraud-map")
def global_fraud_map_api():

    try:
        df = read_history()

        markers = []
        unmapped_locations = []

        if df.empty:
            return jsonify({
                "success": True,
                "stats": {
                    "total_transactions": 0,
                    "fraud_count": 0,
                    "legitimate_count": 0,
                    "mapped_locations": 0,
                    "high_risk_count": 0
                },
                "markers": [],
                "unmapped_locations": []
            })

        df = df.copy()

        df["location"] = (
            df["location"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        df["amount_numeric"] = pd.to_numeric(
            df["amount"],
            errors="coerce"
        ).fillna(0)

        df["risk_numeric"] = pd.to_numeric(
            df["risk_score"],
            errors="coerce"
        ).fillna(0)

        grouped = df.groupby("location")

        for location, group in grouped:

            coordinates = resolve_map_coordinates(location)

            if coordinates is None:
                unmapped_locations.append(location)
                continue

            fraud_count = int(
                group["prediction"]
                .apply(is_fraud_prediction)
                .sum()
            )

            total_count = int(len(group))

            legitimate_count = total_count - fraud_count

            risk_levels = (
                group["risk_level"]
                .fillna("")
                .astype(str)
                .str.upper()
            )

            high_risk_count = int(
                risk_levels.isin(["HIGH", "CRITICAL"]).sum()
            )

            critical_count = int(
                risk_levels.eq("CRITICAL").sum()
            )

            fraud_rate = round(
                (fraud_count / total_count) * 100,
                2
            ) if total_count else 0

            markers.append({
                "location": location,
                "latitude": coordinates[0],
                "longitude": coordinates[1],
                "total_transactions": total_count,
                "fraud_count": fraud_count,
                "legitimate_count": legitimate_count,
                "high_risk_count": high_risk_count,
                "critical_count": critical_count,
                "fraud_rate": fraud_rate,
                "total_amount": round(
                    float(group["amount_numeric"].sum()), 2
                ),
                "average_risk": round(
                    float(group["risk_numeric"].mean()), 2
                )
            })

        fraud_mask = df["prediction"].apply(
            is_fraud_prediction
        )

        risk_levels = (
            df["risk_level"]
            .fillna("")
            .astype(str)
            .str.upper()
        )

        return jsonify({
            "success": True,
            "stats": {
                "total_transactions": int(len(df)),
                "fraud_count": int(fraud_mask.sum()),
                "legitimate_count": int((~fraud_mask).sum()),
                "mapped_locations": int(len(markers)),
                "high_risk_count": int(
                    risk_levels.isin(["HIGH", "CRITICAL"]).sum()
                ),
                "total_amount": round(
                    float(df["amount_numeric"].sum()), 2
                )
            },
            "markers": markers,
            "unmapped_locations": sorted(unmapped_locations)
        })

    except Exception as error:

        app.logger.exception("Global fraud map API failed")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# =========================================================
# FRAUD NETWORK DETECTION
# =========================================================

@app.route("/fraud-network")
def fraud_network():
    return render_template("fraud_network.html")


@app.route("/api/fraud-network")
def api_fraud_network():

    try:
        if not os.path.exists(HISTORY_FILE):
            return jsonify({
                "success": True,
                "nodes": [],
                "edges": [],
                "stats": {
                    "customers": 0,
                    "locations": 0,
                    "fraud_transactions": 0,
                    "suspicious_connections": 0,
                    "total_transactions": 0
                }
            })

        df = pd.read_csv(HISTORY_FILE)

        if df.empty:
            return jsonify({
                "success": True,
                "nodes": [],
                "edges": [],
                "stats": {
                    "customers": 0,
                    "locations": 0,
                    "fraud_transactions": 0,
                    "suspicious_connections": 0,
                    "total_transactions": 0
                }
            })

        # Keep only the latest 500 transactions for graph performance
        df = df.tail(500).copy()

        required_columns = [
            "transaction_id",
            "customer_id",
            "location",
            "prediction",
            "risk_score",
            "amount"
        ]

        for column in required_columns:
            if column not in df.columns:
                df[column] = "Unknown"

        def clean_value(value, fallback="Unknown"):
            if pd.isna(value):
                return fallback

            value = str(value).strip()

            if not value or value.lower() in ("nan", "none", "null"):
                return fallback

            return value

        def numeric_value(value, default=0):
            try:
                return float(value)
            except (ValueError, TypeError):
                return default

        def check_fraud(value):
            value = str(value).strip().lower()

            if "legitimate" in value or "not fraud" in value:
                return False

            return "fraud" in value

        nodes = {}
        edge_data = {}

        fraud_transactions = 0
        total_transactions = len(df)

        for _, row in df.iterrows():

            transaction_id = clean_value(
                row.get("transaction_id"),
                "Unknown Transaction"
            )

            customer_id = clean_value(
                row.get("customer_id"),
                "Unknown Customer"
            )

            location = clean_value(
                row.get("location"),
                "Unknown Location"
            )

            prediction = clean_value(
                row.get("prediction"), ""
            )

            risk_score = numeric_value(
                row.get("risk_score"), 0
            )

            amount = numeric_value(
                row.get("amount"), 0
            )

            is_fraud = check_fraud(prediction)
            is_high_risk = risk_score >= 60

            if is_fraud:
                fraud_transactions += 1

            customer_node_id = "customer:" + customer_id
            location_node_id = "location:" + location

            # Customer node
            if customer_node_id not in nodes:
                nodes[customer_node_id] = {
                    "id": customer_node_id,
                    "label": customer_id,
                    "group": "customer",
                    "shape": "dot",
                    "color": "#38bdf8",
                    "size": 20,
                    "title": f"Customer: {customer_id}",
                    "transactions": 0,
                    "fraud_count": 0,
                    "high_risk_count": 0,
                    "total_amount": 0
                }

            # Location node
            if location_node_id not in nodes:
                nodes[location_node_id] = {
                    "id": location_node_id,
                    "label": location,
                    "group": "location",
                    "shape": "diamond",
                    "color": "#a78bfa",
                    "size": 20,
                    "title": f"Location: {location}",
                    "transactions": 0,
                    "fraud_count": 0,
                    "high_risk_count": 0,
                    "total_amount": 0
                }

            # Update customer statistics
            customer = nodes[customer_node_id]
            customer["transactions"] += 1
            customer["total_amount"] += amount

            if is_fraud:
                customer["fraud_count"] += 1

            if is_high_risk:
                customer["high_risk_count"] += 1

            # Update location statistics
            place = nodes[location_node_id]
            place["transactions"] += 1
            place["total_amount"] += amount

            if is_fraud:
                place["fraud_count"] += 1

            if is_high_risk:
                place["high_risk_count"] += 1

            # Customer-location connection
            edge_id = customer_node_id + "|" + location_node_id

            if edge_id not in edge_data:
                edge_data[edge_id] = {
                    "from": customer_node_id,
                    "to": location_node_id,
                    "transactions": 0,
                    "fraud_count": 0,
                    "high_risk_count": 0,
                    "total_amount": 0
                }

            edge = edge_data[edge_id]
            edge["transactions"] += 1
            edge["total_amount"] += amount

            if is_fraud:
                edge["fraud_count"] += 1

            if is_high_risk:
                edge["high_risk_count"] += 1

        # Style nodes according to detected risk signals
        for node in nodes.values():

            if node["fraud_count"] > 0:
                node["color"] = "#ef4444"
                node["borderWidth"] = 4
                node["size"] = 25 + min(
                    node["fraud_count"] * 4, 20
                )

            elif node["high_risk_count"] > 0:
                node["color"] = "#f59e0b"
                node["size"] = 22

            node["title"] = (
                f"{node['title']}\n"
                f"Transactions: {node['transactions']}\n"
                f"Fraud flagged: {node['fraud_count']}\n"
                f"High risk: {node['high_risk_count']}\n"
                f"Amount: ₹{node['total_amount']:,.2f}"
            )

            node["total_amount"] = round(
                node["total_amount"], 2
            )

        edges = []
        suspicious_connections = 0

        for edge in edge_data.values():

            is_suspicious = (
                edge["fraud_count"] > 0
                or edge["high_risk_count"] > 0
            )

            if is_suspicious:
                suspicious_connections += 1

            edges.append({
                "from": edge["from"],
                "to": edge["to"],
                "width": min(
                    1 + edge["transactions"], 8
                ),
                "color": (
                    "#ef4444" if edge["fraud_count"] > 0
                    else "#f59e0b" if is_suspicious
                    else "#64748b"
                ),
                "dashes": edge["fraud_count"] == 0,
                "title": (
                    f"Transactions: {edge['transactions']}\n"
                    f"Fraud flagged: {edge['fraud_count']}\n"
                    f"High risk: {edge['high_risk_count']}\n"
                    f"Amount: ₹{edge['total_amount']:,.2f}"
                ),
                "transactions": edge["transactions"],
                "fraud_count": edge["fraud_count"],
                "high_risk_count": edge["high_risk_count"],
                "total_amount": round(
                    edge["total_amount"], 2
                )
            })

        stats = {
            "customers": sum(
                1 for n in nodes.values()
                if n["group"] == "customer"
            ),
            "locations": sum(
                1 for n in nodes.values()
                if n["group"] == "location"
            ),
            "fraud_transactions": fraud_transactions,
            "suspicious_connections": suspicious_connections,
            "total_transactions": total_transactions
        }

        return jsonify({
            "success": True,
            "nodes": list(nodes.values()),
            "edges": edges,
            "stats": stats
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "nodes": [],
            "edges": [],
            "stats": {}
        }), 500


# =========================================================
# DOWNLOAD AI INVESTIGATION PDF
# =========================================================

@app.route("/download-ai-report/<report_id>")
def download_ai_report(report_id):

    reports = load_ai_reports()

    report = next(
        (
            item for item in reports
            if item.get("report_id") == report_id
        ),
        None
    )

    if report is None:
        return "AI investigation report not found.", 404

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SecureBankTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        textColor=colors.HexColor("#075985"),
        spaceAfter=8
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#075985"),
        spaceBefore=14,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "ReportText",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=14,
        spaceAfter=6
    )

    answer_style = ParagraphStyle(
        "AIAnswer",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8,
        leading=12,
        textColor=colors.HexColor("#1e293b")
    )

    story = []

    story.append(
        Paragraph(
            "SECUREBANK AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "AI Transaction Investigation Report",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 12))

    transaction_data = [
        ["Transaction ID", str(report.get("transaction_id", "N/A"))],
        ["Amount", "INR " + str(report.get("amount", "N/A"))],
        ["Risk Level", str(report.get("risk_level", "N/A"))],
        ["ML Prediction", str(report.get("prediction", "N/A"))],
        ["Investigation Date", str(report.get("created_at", "N/A"))]
    ]

    table = Table(
        transaction_data,
        colWidths=[45 * mm, 115 * mm]
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1),
             colors.HexColor("#e0f2fe")),
            ("TEXTCOLOR", (0, 0), (0, -1),
             colors.HexColor("#075985")),
            ("GRID", (0, 0), (-1, -1), 0.5,
             colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ])
    )

    story.append(table)

    # Investigation case details and evidence checklist
    case = get_investigation_case(
        str(report.get("transaction_id", "")),
        create=False
    ) or create_investigation_case(report.get("transaction_id", ""))

    story.append(Paragraph("Investigation Case Details", heading_style))
    case_data = [
        ["Case ID", str(case.get("case_id", "N/A"))],
        ["Case Status", str(case.get("case_status", "Open"))],
        ["Assigned Investigator", str(case.get("investigator") or "Not Assigned")],
        ["Last Updated", str(case.get("updated_at", "N/A"))]
    ]
    case_table = Table(case_data, colWidths=[45 * mm, 115 * mm])
    case_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0f2fe")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#075985")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))
    story.append(case_table)

    story.append(Paragraph("Evidence Checklist", heading_style))
    evidence_rows = [["Evidence Item", "Verification Status"]]
    for evidence_key, evidence_label in EVIDENCE_ITEMS.items():
        completed = case.get("evidence", {}).get(evidence_key, False)
        evidence_rows.append([evidence_label, "Completed" if completed else "Pending"])
    evidence_table = Table(evidence_rows, colWidths=[110 * mm, 50 * mm])
    evidence_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#075985")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))
    story.append(evidence_table)

    story.append(Paragraph("Investigator Notes", heading_style))
    notes_text = escape(case.get("notes") or "No investigation notes recorded.")
    story.append(Paragraph(notes_text.replace("\n", "<br/>"), normal_style))

    story.append(
        Paragraph(
            "Investigator Question",
            heading_style
        )
    )

    question = escape(
        str(report.get("question") or "Complete investigation analysis")
    )

    story.append(
        Paragraph(question, normal_style)
    )

    story.append(
        Paragraph(
            "AI Investigation Analysis",
            heading_style
        )
    )

    answer = str(
        report.get("answer") or "No AI analysis available."
    )

    story.append(
        Preformatted(
            escape(answer),
            answer_style
        )
    )

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "<b>Important Disclaimer:</b> This report contains "
            "AI-generated investigation assistance. Model predictions "
            "and risk scores are not proof of fraud. All findings "
            "must be independently verified by an authorised human "
            "investigator before any customer or account action.",
            normal_style
        )
    )

    document.build(story)

    pdf_buffer.seek(0)

    filename = (
        "SecureBank_AI_Report_"
        + str(report.get("transaction_id", "Transaction"))
        + ".pdf"
    )

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename
    )


# =========================================================
# AI INVESTIGATION HISTORY
# =========================================================

@app.route("/ai-investigation-history")
def ai_investigation_history():

    reports = load_ai_reports()

    reports = sorted(
        reports,
        key=lambda x: x.get("created_at", ""),
        reverse=True
    )

    for report in reports:
        case = get_investigation_case(
            str(report.get("transaction_id", "")),
            create=False
        ) or {}
        report["case_id"] = case.get("case_id", report.get("case_id", "N/A"))
        report["case_status"] = case.get("case_status", "Open")
        report["investigator"] = case.get("investigator", "")
        report["notes"] = case.get("notes", "")
        report["evidence"] = case.get("evidence", {})
        evidence = case.get("evidence", {})
        report["evidence_completed"] = sum(1 for value in evidence.values() if value is True)
        report["evidence_total"] = len(EVIDENCE_ITEMS)

    return render_template(
        "ai_investigation_history.html",
        reports=reports
    )


# =========================================================
# 25. START SERVER
# =========================================================

if __name__ == "__main__":

    print("\n======================================")
    print("          SECUREBANK AI")
    print("======================================")

    print(
        "AI Model:",
        "Loaded" if model is not None else "Not Loaded"
    )

    if model_error:
        print("Model Error:", model_error)

    print(
        "Selected Model:",
        model_info.get("model_name", "Unavailable")
    )

    print(
        "Dashboard: http://127.0.0.1:5000"
    )

    print(
        "Health API: http://127.0.0.1:5000/health"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
