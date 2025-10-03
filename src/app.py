from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load model & preprocessor
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "decision_tree.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.pkl")

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)


# Root route - just status check
@app.route("/")
def home():
    return "Loan Sanctioning API is running!"


# Web form route
@app.route("/form", methods=["GET"])
def form():
    return render_template("form.html")


# Handle form submission
@app.route("/predict_form", methods=["POST"])
def predict_form():
    data = request.form.to_dict()
    df = pd.DataFrame([data])

    # Convert numeric fields
    numeric_fields = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
    for field in numeric_fields:
        df[field] = pd.to_numeric(df[field])

    # Preprocess and predict
    X_proc = preprocessor.transform(df)
    pred = model.predict(X_proc)[0]

    result = "Loan Approved ✅" if pred == 1 else "Loan Rejected ❌"
    return render_template("form.html", result=result)


# API endpoint (JSON)
@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.json
    df = pd.DataFrame([data])
    X_proc = preprocessor.transform(df)
    pred = model.predict(X_proc)[0]
    proba = model.predict_proba(X_proc)[0][pred]
    return jsonify({"prediction": int(pred), "confidence": float(proba)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
