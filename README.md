# 🩺 AI-Based Diabetes Prediction System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22+-red.svg)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2+-orange.svg)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A complete end-to-end Machine Learning project that predicts diabetes risk from patient health metrics using the PIMA Indians Diabetes Dataset — with an interactive Streamlit dashboard for real-time predictions.

---

## 📌 Project Overview

This project demonstrates a full ML pipeline:
- **Data preprocessing** — handling missing values and outliers
- **Exploratory Data Analysis** — correlation heatmaps, feature distributions
- **Model training** — Logistic Regression, Random Forest, Decision Tree
- **Model evaluation** — accuracy, confusion matrix, ROC-AUC, F1-score
- **Deployment** — interactive Streamlit dashboard with real-time risk prediction

**Best Model:** Random Forest — **83.1% accuracy**, AUC ~0.88

---

## 🖥️ Dashboard Features

| Feature | Description |
|---------|-------------|
| 🔍 Real-time Prediction | Enter patient data and get instant diabetes risk |
| 📊 Probability Score | View confidence percentage for each prediction |
| 📈 Data Analytics | Explore dataset distributions and correlations |
| 🤖 Model Performance | Confusion matrix, feature importance, metrics |
| 📋 Population Comparison | Compare patient values vs dataset averages |

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| ML | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model Saving | Joblib |

---

## 📂 Project Structure

```
diabetes_prediction/
│
├── app.py                  # Streamlit dashboard (main file)
├── model.pkl               # Trained Random Forest model
├── scaler.pkl              # Fitted StandardScaler
├── features.pkl            # Feature column names
├── diabetes.csv            # PIMA Indians Diabetes Dataset
├── requirements.txt        # Python dependencies
├── notebook.ipynb          # Full EDA + model training notebook
└── README.md               # This file
```

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/diabetes-prediction.git
cd diabetes-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit dashboard
```bash
streamlit run app.py
```

### 4. Open in browser
```
http://localhost:8501
```

---

## 📊 Dataset

- **Source:** PIMA Indians Diabetes Dataset
- **Records:** 768 patients
- **Features:** 8 clinical health metrics
- **Target:** Binary (0 = Non-Diabetic, 1 = Diabetic)

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mmHg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin (μU/mL) |
| BMI | Body Mass Index (kg/m²) |
| DiabetesPedigreeFunction | Family history likelihood score |
| Age | Age in years |

---

## 🤖 Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 85.7% | 0.86 | 0.86 | 0.86 |
| **Random Forest ✅** | **83.1%** | **0.82** | **0.83** | **0.83** |
| Decision Tree | 78.6% | 0.79 | 0.79 | 0.79 |

> Random Forest was selected for its robustness and resistance to overfitting.

---

## 📸 Screenshots

> Dashboard screenshots to be added after deployment.

- `screenshots/prediction_page.png`
- `screenshots/analytics_page.png`
- `screenshots/model_performance.png`

---

## 🔮 Future Improvements

- [ ] Add XGBoost and SVM models for comparison
- [ ] Implement SHAP values for explainability
- [ ] Add patient history tracking
- [ ] Deploy to Streamlit Cloud / Heroku
- [ ] Add multilingual support
- [ ] Integrate real hospital API data

---

## 👤 Author

**Ayush Mishra**  
B.Tech Biotechnology — NSUT Delhi (2022–26)  
📧 ayush.mishra.ug22@nsut.ac.in  
Internships: Dabur (Data Analytics) · NIPGR (Genomic Data Curation)

---

## 📄 License

This project is licensed under the MIT License.
