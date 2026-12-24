# 🏥 HealthAssist – AI-Based Clinical Decision Support System

HealthAssist is a web-based AI-powered Clinical Decision Support System (CDSS) designed to assist doctors and patients in early disease risk prediction and preventive healthcare planning.
The system integrates Machine Learning models, medical report analysis, and interactive dashboards to provide explainable and user-friendly health insights.


# 🚀 Features
🔐 Authentication

Role-based login (Patient / Admin)

Secure session handling

🧠 Disease Risk Prediction (Form-Based)

❤️ Heart Disease

🩸 Diabetes

🧬 Kidney Disease

🧪 Urinalysis Abnormality


# Each module:

Accepts clinical parameters

Predicts risk level (Low / Medium / High)

Shows severity %, probability, and doctor recommendations

Includes visual risk charts


# 📄 Medical Report Analysis (OCR-Based)

Upload PDF / Image medical reports

OCR using Tesseract + PDFPlumber

Automatic extraction of lab values

Multi-disease prediction from a single report

Results displayed on dashboard


# 📊 Dashboard

Centralized patient dashboard

Disease module navigation

Medical report summary cards

Visual anatomy and profile UI

# 🛠 Admin Dashboard

System monitoring

Model status overview

Risk distribution charts (demo analytics)

Future-ready for user management

# 🧩 Tech Stack
Frontend

HTML5, CSS3

Jinja2 Templates

Chart.js for visualizations

Backend

Python

Flask Framework

Machine Learning

Scikit-learn

Joblib (model persistence)

OCR & File Processing

Tesseract OCR

PyTesseract

PDFPlumber

Pillow (PIL)

# 📁 Project Structure
HealthAssist/

│

├── app.py

├── models/

│   ├── heart_risk_model.pkl

│   ├── diabetes_risk_model.pkl

│   ├── kidney_risk_model.pkl

│   └── urinalysis_risk_pipeline.pkl

│

├── templates/

│   ├── base.html

│   ├── login.html

│   ├── dashboard.html

│   ├── heart.html

│   ├── diabetes.html

│   ├── kidney.html

│   ├── urine.html

│   ├── report_upload.html

│   ├── result.html

│   ├── admin_dashboard.html

│   └── error.html

│

├── static/

│   └── images/

│

├── data/

│   └── uploaded_reports

│

└── README.md

# 🔑 Default Login Credentials
👤 Patient

Username: patient

Password: patient123

🛠 Admin

Username: admin

Password: admin123

# ⚙ Installation & Setup
1️⃣ Clone Repository
git clone https://github.com/your-username/healthassist.git
cd healthassist

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Install Tesseract OCR (Required)

Download from: https://github.com/UB-Mannheim/tesseract/wiki

Install Tesseract and, if it is not in the default Windows location, set `TESSERACT_CMD`.

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

4️⃣ Run Application
python app.py

5️⃣ Open Browser
http://127.0.0.1:5000

# Optional Nearby Provider Directory

The results page can show provider names, addresses, phone numbers, and websites using Google Places API (New). To enable it, enable Places API (New) for a Google Cloud project, create and restrict an API key, then set `GOOGLE_PLACES_API_KEY` in the app environment. For local PowerShell:

```powershell
$env:GOOGLE_PLACES_API_KEY = "your-key"
py -3.13 app.py
```

For hosted deployments, add `GOOGLE_PLACES_API_KEY` in the service's environment settings. Do not commit the key or paste it into chat. Without the key, the Google Maps search link remains available. Provider listings can be incomplete or outdated; patients must call clinics to confirm details and appointment availability. This integration does not show slots or book appointments.

# ⚠ Disclaimer

This system provides AI-based risk estimation only and does not replace professional medical diagnosis or treatment.
Always consult a qualified healthcare professional for clinical decisions.

# ☁️ Demo Deployment (Render)

The repository includes a Render Blueprint and Dockerfile. To create a demo service:

1. Push the project to GitHub.
2. In Render, choose **New → Blueprint** and select this repository.
3. Review the generated `FLASK_SECRET_KEY`, `PATIENT_PASSWORD`, and `ADMIN_PASSWORD` values in the service environment settings.
4. Deploy the service and use the generated patient/admin passwords with usernames `patient` and `admin`.

Uploaded files and the free service filesystem are temporary. Do not upload real patient records or use this demo for clinical decisions. The default credentials in this README are for local development only.

# 🌱 Future Enhancements

Explainable AI (SHAP / Grad-CAM)

Doctor recommendation engine

PDF health report generation

Cloud deployment

Real hospital data integration

# 👨‍💻 Author

Chandu Chinthada
AI & Healthcare ML Project
