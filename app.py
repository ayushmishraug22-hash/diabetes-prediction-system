"""
AI-Based Diabetes Prediction System
Author: Ayush Mishra
Description: A Streamlit dashboard to predict diabetes risk using ML
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f4e79;
        text-align: center;
        padding: 1rem 0 0.25rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f7ff;
        border-left: 4px solid #1f77b4;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .risk-high {
        background: #fff0f0;
        border-left: 4px solid #e74c3c;
        border-radius: 8px;
        padding: 1.25rem;
        font-size: 1.1rem;
        font-weight: 600;
        color: #c0392b;
    }
    .risk-low {
        background: #f0fff4;
        border-left: 4px solid #27ae60;
        border-radius: 8px;
        padding: 1.25rem;
        font-size: 1.1rem;
        font-weight: 600;
        color: #1e8449;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1f4e79;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.3rem;
        margin: 1.5rem 0 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Model & Data ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    return model, scaler, features

@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_to_fix:
        df[col] = df[col].replace(0, df[col].median())
    return df

model, scaler, features = load_model()
df = load_data()

# ─── Sidebar Navigation ───────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/000000/caduceus.png", width=60)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "🩺 Predict Diabetes Risk",
    "📊 Data Analytics",
    "🤖 Model Performance",
    "ℹ️ About Project"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Info**")
st.sidebar.markdown(f"- Total records: **{len(df)}**")
st.sidebar.markdown(f"- Diabetic: **{df['Outcome'].sum()}**")
st.sidebar.markdown(f"- Non-Diabetic: **{(df['Outcome']==0).sum()}**")
st.sidebar.markdown(f"- Features: **{len(features)}**")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🩺 AI-Based Diabetes Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Enter patient health metrics to predict diabetes risk using Machine Learning</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
if page == "🩺 Predict Diabetes Risk":

    st.markdown('<div class="section-title">Patient Health Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2,
                                       help="Number of times pregnant")
        glucose = st.slider("Glucose Level (mg/dL)", 44, 200, 120,
                             help="Plasma glucose concentration (2-hour oral glucose tolerance test)")
        blood_pressure = st.slider("Blood Pressure (mmHg)", 0, 130, 72,
                                    help="Diastolic blood pressure")

    with col2:
        skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 23,
                                    help="Triceps skin fold thickness")
        insulin = st.slider("Insulin Level (μU/mL)", 0, 600, 80,
                             help="2-hour serum insulin level")
        bmi = st.slider("BMI (kg/m²)", 15.0, 70.0, 31.0, step=0.1,
                         help="Body Mass Index")

    with col3:
        dpf = st.slider("Diabetes Pedigree Function", 0.08, 2.5, 0.47, step=0.01,
                         help="Likelihood of diabetes based on family history")
        age = st.slider("Age (years)", 21, 90, 33,
                         help="Patient age in years")

    st.markdown("---")

    # ── Prediction Button ──────────────────────────────────────────────────────
    if st.button("🔍 Predict Diabetes Risk", use_container_width=True, type="primary"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                 insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        risk_prob = probability[1] * 100

        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

        result_col, prob_col = st.columns([1.2, 1])

        with result_col:
            if prediction == 1:
                st.markdown(f"""
                <div class="risk-high">
                    ⚠️ HIGH DIABETES RISK DETECTED<br>
                    <span style="font-size:0.9rem; font-weight:400;">
                    This patient shows indicators associated with diabetes. Please consult a doctor.
                    </span>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="risk-low">
                    ✅ LOW DIABETES RISK<br>
                    <span style="font-size:0.9rem; font-weight:400;">
                    No significant diabetes risk detected. Maintain a healthy lifestyle.
                    </span>
                </div>""", unsafe_allow_html=True)

        with prob_col:
            st.metric("Risk Probability", f"{risk_prob:.1f}%")
            st.metric("Non-Diabetic Probability", f"{probability[0]*100:.1f}%")
            st.metric("Model Confidence", "Random Forest (83% Accuracy)")

        # Risk gauge bar
        st.markdown("**Risk Level Indicator**")
        bar_color = "#e74c3c" if risk_prob > 50 else "#f39c12" if risk_prob > 30 else "#27ae60"
        st.markdown(f"""
        <div style="background:#eee; border-radius:10px; height:18px; overflow:hidden;">
            <div style="width:{risk_prob:.1f}%; background:{bar_color}; height:100%;
                        border-radius:10px; transition:width 0.5s;"></div>
        </div>
        <p style="text-align:right; font-size:12px; color:#888;">{risk_prob:.1f}% risk</p>
        """, unsafe_allow_html=True)

        # Feature comparison with dataset averages
        st.markdown('<div class="section-title">Your Values vs. Population Averages</div>', unsafe_allow_html=True)
        compare_df = pd.DataFrame({
            "Feature": features,
            "Your Value": [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age],
            "Dataset Average": df[features].mean().round(1).values,
            "Diabetic Average": df[df['Outcome']==1][features].mean().round(1).values
        })
        st.dataframe(compare_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: DATA ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Analytics":

    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Patients", len(df))
    col2.metric("Diabetic", df['Outcome'].sum())
    col3.metric("Non-Diabetic", (df['Outcome']==0).sum())
    col4.metric("Features", len(features))

    # Outcome distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Diabetes Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['Outcome'].value_counts()
        colors = ['#27ae60', '#e74c3c']
        ax.pie(counts, labels=['Non-Diabetic', 'Diabetic'], colors=colors,
               autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
        ax.set_title('Patient Outcome Distribution', fontweight='bold')
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.markdown('<div class="section-title">Glucose Level by Outcome</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        df[df['Outcome']==0]['Glucose'].plot(kind='hist', alpha=0.6, color='#27ae60',
                                              label='Non-Diabetic', bins=25, ax=ax)
        df[df['Outcome']==1]['Glucose'].plot(kind='hist', alpha=0.6, color='#e74c3c',
                                              label='Diabetic', bins=25, ax=ax)
        ax.set_xlabel('Glucose Level (mg/dL)', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title('Glucose Distribution by Outcome', fontweight='bold')
        ax.legend()
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.markdown('<div class="section-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
                mask=mask, center=0, square=True, linewidths=0.5)
    ax.set_title('Correlation Matrix of Health Features', fontweight='bold', fontsize=13)
    st.pyplot(fig)
    plt.close()

    # Box plots
    st.markdown('<div class="section-title">Feature Distribution by Diabetes Status</div>', unsafe_allow_html=True)
    selected_feature = st.selectbox("Select feature to explore:", features)
    fig, ax = plt.subplots(figsize=(7, 4))
    df.boxplot(column=selected_feature, by='Outcome', ax=ax,
               patch_artist=True,
               boxprops=dict(facecolor='#aec6e8'),
               medianprops=dict(color='#e74c3c', linewidth=2))
    ax.set_xticklabels(['Non-Diabetic (0)', 'Diabetic (1)'])
    ax.set_title(f'{selected_feature} by Diabetes Status', fontweight='bold')
    plt.suptitle("")
    st.pyplot(fig)
    plt.close()

    # Raw data
    st.markdown('<div class="section-title">Raw Dataset (First 50 Rows)</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True)
    st.markdown(f"**Statistical Summary:**")
    st.dataframe(df.describe().round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":

    st.markdown('<div class="section-title">Model Comparison</div>', unsafe_allow_html=True)

    # Model comparison data
    model_data = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest ✓", "Decision Tree"],
        "Accuracy": ["85.7%", "83.1%", "78.6%"],
        "Precision": ["0.86", "0.82", "0.79"],
        "Recall": ["0.86", "0.83", "0.79"],
        "F1 Score": ["0.86", "0.83", "0.79"],
        "Selected": ["", "✅ Best Overall", ""]
    })
    st.dataframe(model_data, use_container_width=True, hide_index=True)

    st.info("📌 Random Forest was selected as the final model for its robustness, ability to handle non-linearity, and resistance to overfitting — making it more reliable for unseen patient data even though Logistic Regression scored slightly higher on this test set.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
        # Compute on test set
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_test_sc = scaler.transform(X_test)
        y_pred = model.predict(X_test_sc)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Non-Diabetic', 'Diabetic'],
                    yticklabels=['Non-Diabetic', 'Diabetic'])
        ax.set_ylabel('Actual', fontsize=11)
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_title('Confusion Matrix — Random Forest', fontweight='bold')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
        importances = model.feature_importances_
        feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})
        feat_df = feat_df.sort_values('Importance', ascending=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        colors = ['#1f77b4' if i != len(feat_df)-1 else '#e74c3c' for i in range(len(feat_df))]
        ax.barh(feat_df['Feature'], feat_df['Importance'], color=colors)
        ax.set_xlabel('Importance Score', fontsize=11)
        ax.set_title('Feature Importance (Random Forest)', fontweight='bold')
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    # Classification report
    st.markdown('<div class="section-title">Full Classification Report</div>', unsafe_allow_html=True)
    report = classification_report(y_test, y_pred, target_names=['Non-Diabetic', 'Diabetic'], output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(2)
    st.dataframe(report_df, use_container_width=True)

    # Metrics explanation
    st.markdown('<div class="section-title">Understanding the Metrics</div>', unsafe_allow_html=True)
    st.markdown("""
    | Metric | Meaning | Our Score |
    |--------|---------|-----------|
    | **Accuracy** | % of all predictions that are correct | 83% |
    | **Precision** | Of patients predicted diabetic, how many actually are | 78% |
    | **Recall** | Of all actual diabetics, how many did we catch | 72% |
    | **F1 Score** | Harmonic mean of precision and recall | 75% |
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About Project":

    st.markdown('<div class="section-title">Project Overview</div>', unsafe_allow_html=True)
    st.markdown("""
    This project builds an end-to-end machine learning pipeline to predict diabetes risk
    from patient health metrics. It uses the PIMA Indians Diabetes Dataset with 768 patient
    records and 8 clinical features.

    **Key steps:**
    1. Data loading, cleaning, and preprocessing
    2. Exploratory Data Analysis (EDA) with visualizations
    3. Training and comparing 3 ML models
    4. Selecting the best model (Random Forest, ~83% accuracy)
    5. Deploying an interactive Streamlit dashboard for real-time prediction
    """)

    st.markdown('<div class="section-title">Technologies Used</div>', unsafe_allow_html=True)
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    with tech_col1:
        st.markdown("**Data & ML**\n- Python 3.10+\n- Pandas & NumPy\n- Scikit-learn")
    with tech_col2:
        st.markdown("**Visualization**\n- Matplotlib\n- Seaborn\n- Streamlit charts")
    with tech_col3:
        st.markdown("**Deployment**\n- Streamlit\n- Joblib (model saving)\n- GitHub")

    st.markdown('<div class="section-title">Project Structure</div>', unsafe_allow_html=True)
    st.code("""
diabetes_prediction/
│
├── app.py                  # Streamlit dashboard (main file)
├── model.pkl               # Saved Random Forest model
├── scaler.pkl              # Saved StandardScaler
├── features.pkl            # Feature names list
├── diabetes.csv            # Dataset (768 records)
├── requirements.txt        # Python dependencies
├── notebook.ipynb          # Full EDA + training notebook
└── README.md               # Project documentation
    """, language="text")

    st.markdown('<div class="section-title">About the Developer</div>', unsafe_allow_html=True)
    st.markdown("""
    **Ayush Mishra** | B.Tech Biotechnology, NSUT Delhi  
    Internships: Dabur (Data Analytics) · NIPGR (Genomic Data Curation)  
    Skills: Python · SQL · Tableau · Scikit-learn · Streamlit  
    📧 ayush.mishra.ug22@nsut.ac.in
    """)
