from flask import Flask, jsonify, render_template, request, redirect, session
import json
import joblib
import numpy as np
import os
import pandas as pd
import pytesseract
import pdfplumber
from PIL import Image
import re
import urllib.error
import urllib.request
from werkzeug.utils import secure_filename

# ================= APP CONFIG =================
app = Flask(__name__)

IS_PRODUCTION = os.environ.get("APP_ENV", "development").lower() == "production"
required_production_settings = ("FLASK_SECRET_KEY", "PATIENT_PASSWORD", "ADMIN_PASSWORD")
missing_production_settings = [
    key for key in required_production_settings if not os.environ.get(key)
]
if IS_PRODUCTION and missing_production_settings:
    raise RuntimeError(
        "Missing required production environment variables: "
        + ", ".join(missing_production_settings)
    )

app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=IS_PRODUCTION,
)

UPLOAD_FOLDER = os.path.join(app.root_path, os.environ.get("UPLOAD_FOLDER", "data"))
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB

tesseract_cmd = os.environ.get("TESSERACT_CMD")
if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
elif os.name == "nt":
    windows_tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(windows_tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = windows_tesseract_path

# ================= LOAD MODELS =================
heart_model = joblib.load("models/heart_risk_model.pkl")
diabetes_model = joblib.load("models/diabetes_risk_model.pkl")
kidney_model = joblib.load("models/kidney_risk_model.pkl")
urine_model = joblib.load("models/urinalysis_risk_pipeline.pkl")

urine_preprocessor = urine_model.named_steps["preprocess"]
urine_categorical_columns = urine_preprocessor.transformers_[0][2]
urine_categorical_values = urine_preprocessor.named_transformers_["cat"].categories_
urine_form_options = dict(zip(urine_categorical_columns, urine_categorical_values))

# ===== MEDICAL REPORT MODELS =====
ckd_report_model = joblib.load("models/ckd_medical_report_model.pkl")
ckd_report_scaler = joblib.load("models/ckd_scaler.pkl")

diabetes_report_model = joblib.load("models/diabetes_medical_report_model.pkl")
diabetes_report_scaler = joblib.load("models/diabetes_scaler.pkl")

heart_report_model = joblib.load("models/heart_medical_report_model.pkl")
heart_report_scaler = joblib.load("models/heart_scaler.pkl")

urine_report_model = joblib.load("models/urinalysis_medical_report_model.pkl")
urine_report_scaler = joblib.load("models/urinalysis_scaler.pkl")

# ================= UTILITIES =================
def risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"


def doctor_recommendation(disease, risk):
    if disease == "Heart Disease":
        return "Consult a Cardiologist immediately" if risk == "High Risk" else "Routine cardiac monitoring advised"
    if disease == "Diabetes":
        return "Consult an Endocrinologist" if risk != "Low Risk" else "Maintain lifestyle & monitoring"
    if disease == "Kidney Disease":
        return "Consult a Nephrologist" if risk == "High Risk" else "Regular renal checkups advised"
    if disease == "Urinalysis":
        return "Consult a General Physician" if risk != "Low Risk" else "Hydration & observation advised"


# ================= OCR HELPERS =================
def extract_text_from_report(file_path):
    if file_path.lower().endswith(".pdf"):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                if page.extract_text():
                    text += page.extract_text()
        return text
    else:
        return pytesseract.image_to_string(Image.open(file_path))


def extract_report_values(text):
    patterns = {
        "age": r"age[:\s]+(\d+)",
        "bp": r"bp[:\s]+(\d+)",
        "glucose": r"glucose[:\s]+(\d+)",
        "creatinine": r"creatinine[:\s]+([\d\.]+)",
        "hemoglobin": r"hemoglobin[:\s]+([\d\.]+)",
        "cholesterol": r"cholesterol[:\s]+(\d+)",
        "protein": r"protein[:\s]+(\d+)",
        "urea": r"urea[:\s]+(\d+)"
    }

    values = {}
    for k, p in patterns.items():
        m = re.search(p, text, re.IGNORECASE)
        if m:
            values[k] = float(m.group(1))
    return values


# ================= AUTH =================
@app.route("/", methods=["GET"])
def login_page():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username")
    password = request.form.get("password")
    role = request.form.get("role")

    users = {
        "patient": {
            "username": os.environ.get("PATIENT_USERNAME", "patient"),
            "password": os.environ.get("PATIENT_PASSWORD", "patient123"),
        },
        "admin": {
            "username": os.environ.get("ADMIN_USERNAME", "admin"),
            "password": os.environ.get("ADMIN_PASSWORD", "admin123"),
        },
    }

    if role in users and username == users[role]["username"] and password == users[role]["password"]:
        session["user"] = username
        session["role"] = role
        return redirect("/admin" if role == "admin" else "/dashboard")

    return render_template("login.html", error="❌ Invalid username, password, or role")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ================= PAGES =================
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("dashboard.html")


@app.route("/heart")
def heart_page():
    if "user" not in session:
        return redirect("/")
    return render_template("heart.html")


@app.route("/diabetes")
def diabetes_page():
    if "user" not in session:
        return redirect("/")
    return render_template("diabetes.html")


@app.route("/kidney")
def kidney_page():
    if "user" not in session:
        return redirect("/")
    return render_template("kidney.html")


@app.route("/urine")
def urine_page():
    if "user" not in session:
        return redirect("/")
    return render_template("urine.html", urine_form_options=urine_form_options)


@app.route("/report")
def report_page():
    if "user" not in session:
        return redirect("/")
    return render_template("report_upload.html")


@app.route("/api/providers", methods=["POST"])
def nearby_providers():
    if "user" not in session:
        return jsonify(error="Please log in to search for providers."), 401

    api_key = os.environ.get("GOOGLE_PLACES_API_KEY")
    if not api_key:
        return jsonify(
            error="Provider details are not configured. You can still use the Google Maps search."
        ), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON request with a location and condition."), 400

    location = data.get("location")
    disease = data.get("disease")
    specialists = {
        "Heart Disease": "cardiologist",
        "Diabetes": "endocrinologist or primary care doctor",
        "Kidney Disease": "nephrologist",
        "Urinalysis": "primary care doctor",
    }
    if not isinstance(location, str) or not location.strip() or len(location) > 120:
        return jsonify(error="Enter a city or ZIP/postal code up to 120 characters."), 400
    location = location.strip()
    if re.search(r"[\x00-\x1f\x7f]", location):
        return jsonify(error="Location contains unsupported characters."), 400
    if not isinstance(disease, str) or disease not in specialists:
        return jsonify(error="Select a supported condition before searching."), 400

    payload = json.dumps({
        "textQuery": f"{specialists[disease]} near {location}",
        "maxResultCount": 5,
    }).encode("utf-8")
    api_request = urllib.request.Request(
        "https://places.googleapis.com/v1/places:searchText",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": (
                "places.displayName,places.formattedAddress,"
                "places.nationalPhoneNumber,places.websiteUri"
            ),
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(api_request, timeout=10) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        app.logger.warning("Google Places provider lookup failed with HTTP %s", error.code)
        return jsonify(error="Provider lookup failed. Try again or use Google Maps search."), 502
    except (urllib.error.URLError, TimeoutError):
        app.logger.warning("Google Places provider lookup could not reach the service.")
        return jsonify(error="Provider lookup is temporarily unavailable. Try Google Maps search."), 502
    except (UnicodeDecodeError, json.JSONDecodeError):
        app.logger.error("Google Places returned an invalid provider response.")
        return jsonify(error="Provider lookup returned an invalid response. Try Google Maps search."), 502

    if not isinstance(response_data, dict):
        app.logger.error("Google Places returned an unexpected provider response.")
        return jsonify(error="Provider lookup returned an invalid response. Try Google Maps search."), 502

    providers = []
    places = response_data.get("places", [])
    if isinstance(places, list):
        for place in places:
            if not isinstance(place, dict):
                continue
            display_name = place.get("displayName")
            name = display_name.get("text") if isinstance(display_name, dict) else None
            if not isinstance(name, str) or not name.strip():
                continue
            address = place.get("formattedAddress")
            phone = place.get("nationalPhoneNumber")
            website = place.get("websiteUri")
            providers.append({
                "name": name,
                "address": address if isinstance(address, str) else "",
                "phone": phone if isinstance(phone, str) else "",
                "website": website if isinstance(website, str) else "",
            })

    return jsonify(providers=providers)


# ================= FORM PREDICTIONS =================
@app.route("/predict/heart", methods=["POST"])
def predict_heart():
    try:
        data = [float(request.form[x]) for x in [
            "age","sex","cp","trestbps","chol","fbs",
            "restecg","thalach","exang","oldpeak","slope","ca","thal"
        ]]
        prob = heart_model.predict_proba([data])[0][1]
        risk = risk_level(prob)

        return render_template(
            "result.html",
            title="Heart Disease",
            risk=risk,
            severity=round(prob*100,2),
            probability=round(prob*100,2),
            recommendation=doctor_recommendation("Heart Disease", risk)
        )
    except:
        return render_template("error.html", error_message="Invalid heart input values.")


@app.route("/predict/diabetes", methods=["POST"])
def predict_diabetes():
    try:
        data = [float(request.form[x]) for x in [
            "pregnancies","glucose","bp_d","skin",
            "insulin","bmi","dpf","age_d"
        ]]
        prob = diabetes_model.predict_proba([data])[0][1]
        risk = risk_level(prob)

        return render_template(
            "result.html",
            title="Diabetes",
            risk=risk,
            severity=round(prob*100,2),
            probability=round(prob*100,2),
            recommendation=doctor_recommendation("Diabetes", risk)
        )
    except:
        return render_template("error.html", error_message="Invalid diabetes input values.")


@app.route("/predict/kidney", methods=["POST"])
def predict_kidney():
    try:
        data = [float(request.form[x]) for x in [
            "age_k","bp_k","sg","al","su","bgr","bu",
            "sc","sod","pot","hemo","htn","dm","appet","pe","ane"
        ]]
        prob = kidney_model.predict_proba([data])[0][1]
        risk = risk_level(prob)

        return render_template(
            "result.html",
            title="Kidney Disease",
            risk=risk,
            severity=round(prob*100,2),
            probability=round(prob*100,2),
            recommendation=doctor_recommendation("Kidney Disease", risk)
        )
    except:
        return render_template("error.html", error_message="Invalid kidney input values.")


@app.route("/predict/urine", methods=["POST"])
def predict_urine():
    try:
        values = request.form.to_dict()
        for field in ("Age", "pH", "Specific Gravity"):
            values[field] = float(values[field])
        df = pd.DataFrame([values])
        prob = urine_model.predict_proba(df)[0][1]
        risk = risk_level(prob)

        return render_template(
            "result.html",
            title="Urinalysis",
            risk=risk,
            severity=round(prob*100,2),
            probability=round(prob*100,2),
            recommendation=doctor_recommendation("Urinalysis", risk)
        )
    except:
        return render_template("error.html", error_message="Invalid urinalysis input values.")


# ================= MEDICAL REPORT UPLOAD =================
@app.route("/upload_report", methods=["POST"])
def upload_report():
    if "user" not in session:
        return redirect("/")

    if "report" not in request.files:
        return render_template("error.html", error_message="No report uploaded.")

    file = request.files["report"]

    if file.filename == "":
        return render_template("error.html", error_message="No file selected.")

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    # OCR
    text = extract_text_from_report(file_path)
    values = extract_report_values(text)

    results = {}

    # ---------- KIDNEY ----------
    if "creatinine" in values:
        df = pd.DataFrame([{
            "age": values.get("age", 45),
            "bp (Diastolic)": values.get("bp", 80),
            "bgr": values.get("glucose", 120),
            "bu": values.get("urea", 40),
            "sc": values.get("creatinine", 1.2),
            "hemo": values.get("hemoglobin", 12)
        }])
        X = ckd_report_scaler.transform(df)
        results["Kidney Disease"] = (
            "Detected" if ckd_report_model.predict(X)[0] == 1 else "Not Detected"
        )

    # ---------- DIABETES ----------
    if "glucose" in values:
        df = pd.DataFrame([{
            "Age": values.get("age", 45),
            "Glucose": values.get("glucose", 120),
            "BloodPressure": values.get("bp", 80),
            "BMI": 25
        }])
        X = diabetes_report_scaler.transform(df)
        results["Diabetes"] = (
            "Detected" if diabetes_report_model.predict(X)[0] == 1 else "Not Detected"
        )

    # ---------- HEART ----------
    if "cholesterol" in values:
        df = pd.DataFrame([{
            "age": values.get("age", 45),
            "trestbps": values.get("bp", 120),
            "chol": values.get("cholesterol", 180),
            "thalach": 150
        }])
        X = heart_report_scaler.transform(df)
        results["Heart Disease"] = (
            "Risk Detected" if heart_report_model.predict(X)[0] == 1 else "Normal"
        )

    # ---------- URINE ----------
    if "protein" in values:
        df = pd.DataFrame([{
            "Glucose": values.get("glucose", 0),
            "Protein": values.get("protein", 0),
            "pH": 6,
            "Specific Gravity": 1.02,
            "WBC": 2,
            "RBC": 1
        }])
        X = urine_report_scaler.transform(df)
        results["Urinalysis"] = (
            "Abnormal" if urine_report_model.predict(X)[0] == 1 else "Normal"
        )

    # ---------- SAFETY ----------
    if not results:
        return render_template(
            "error.html",
            error_message="No recognizable medical parameters found in the uploaded report."
        )

    return render_template("dashboard.html", results=results)

# ================= ADMIN =================
@app.route("/admin")
def admin_dashboard():
    if session.get("role") != "admin":
        return redirect("/dashboard")
    return render_template("admin_dashboard.html")


# ================= RUN =================
if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "").lower() == "true" and not IS_PRODUCTION
    app.run(
        debug=debug,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
    )
