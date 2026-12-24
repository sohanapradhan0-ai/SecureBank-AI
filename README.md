# 🏦 SecureBank AI – Intelligent Banking Fraud Detection System

An AI-powered banking fraud detection and investigation platform built using Python, Machine Learning, Flask, and Generative AI.

SecureBank AI helps identify suspicious banking transactions, analyze fraud patterns, monitor transaction activities, and generate AI-powered investigation reports.

## 📸 Project Screenshots

### 1. Fraud Detection Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Advanced Fraud Analytics
![Analytics](screenshots/analytics.png)

### 3. AI Fraud Detection
![Fraud Detection](screenshots/fraud-detection.png)

### 4. AI Investigation Center
![AI Investigation](screenshots/ai-investigation.png)

### 5. Investigation History
![Investigation History](screenshots/investigation-history.png)

### 6. Live Transaction Monitoring
![Live Monitoring](screenshots/live-monitoring.png)

---

## 🚀 Key Features

- **AI-Based Fraud Detection** – Detect potentially fraudulent banking transactions using Machine Learning.
- **Random Forest Model** – Predict transaction risk using a trained classification model.
- **AI Investigation Assistant** – Analyze suspicious transactions with Generative AI.
- **Fraud Analytics Dashboard** – Visualize transaction trends and fraud patterns.
- **Live Transaction Monitoring** – Monitor transaction activity through a dedicated interface.
- **Investigation Case Management** – Create and track investigation cases.
- **Evidence Checklist** – Track customer verification, device checks, location checks, and supporting documents.
- **Investigation History** – View previously generated investigation reports.
- **PDF Report Generation** – Export AI investigation reports as PDF files.
- **Fraud Network Analysis** – Explore suspicious relationships and transaction patterns.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy |
| Generative AI | Groq API |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js |
| PDF Generation | ReportLab |
| Environment Management | Python Virtual Environment |
| Version Control | Git & GitHub |

## 📂 Project Structure

```text
Banking_fraud_detection/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
├── templates/
├── static/
├── screenshots/
│
└── Other project files
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/SecureBank-AI.git
```

### 2. Open the project directory

```bash
cd SecureBank-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

### 7. Run the application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## 🤖 Machine Learning

SecureBank AI uses a Random Forest classification model to evaluate transaction data and identify potentially suspicious activity.

The model's output is intended to support fraud review and investigation, not replace human verification.

## 🧠 Generative AI Investigation

The AI Investigation Assistant helps investigators:

- Review suspicious transaction details.
- Generate investigation summaries.
- Identify potential risk indicators.
- Prepare investigation reports.
- Maintain investigation notes and evidence checklists.

## 🔐 Security & Privacy

- API credentials are stored in environment variables.
- Private investigation data should not be committed to GitHub.
- Real customer information and banking records must not be published.
- AI-generated investigation results require human review.

## 🔮 Future Enhancements

- Real-time banking API integration.
- Advanced anomaly detection.
- Graph-based fraud relationship analysis.
- Explainable AI (XAI).
- Role-based investigator access.
- Advanced fraud alert notifications.

## 👨‍💻 Developer

**Project:** SecureBank AI  
**Domain:** Artificial Intelligence | Machine Learning | FinTech  
**Type:** Academic / Portfolio Project

---

⭐ If you find this project interesting, consider giving it a star!

**Disclaimer:** This is an educational and portfolio project. It is not a production banking security system and has not been validated for real-world financial decisions.
