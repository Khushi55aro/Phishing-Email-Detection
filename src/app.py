# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: app.py — Streamlit Web Application
# =============================================================================

"""
Streamlit Web Application
---------------------------
A user-friendly web interface for testing the phishing email detector.

Features:
    - Text area for pasting email content
    - "Analyze" button for classification
    - Prediction result with confidence gauge
    - Side-by-side results from all 4 models
    - Professional UI with IICT branding colors

Usage:
    streamlit run src/app.py
"""

import os
import sys
import streamlit as st
import joblib
import numpy as np
import json

# Add project root and src to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import preprocess_text
from src.feature_extraction import extract_features_single


# -------------------------------------------------------------------------
# Page Configuration
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="Phishing Email Detector | IICT Project",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------------------------------------------------
# Custom CSS Styling
# -------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main container */
    .main {
        background-color: #f8f9fa;
    }

    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #1565c0 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .header-container h1 {
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
    }
    .header-container p {
        font-size: 1.1rem;
        opacity: 0.9;
    }

    /* Result cards */
    .result-phishing {
        background: linear-gradient(135deg, #ff5252, #d32f2f);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(211,47,47,0.3);
    }
    .result-legitimate {
        background: linear-gradient(135deg, #4caf50, #2e7d32);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(46,125,50,0.3);
    }
    .result-label {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .result-confidence {
        font-size: 1.3rem;
        opacity: 0.95;
    }

    /* Model cards */
    .model-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #1565c0;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 1rem;
        color: #666;
        font-size: 0.85rem;
        margin-top: 3rem;
        border-top: 1px solid #ddd;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------------
# Load Models
# -------------------------------------------------------------------------
@st.cache_resource
def load_all_models():
    """Load all trained models and vectorizer."""
    models_dir = os.path.join(project_root, "models")
    models = {}

    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "Naive Bayes": "naive_bayes.pkl",
        "MLPClassifier": "mlpclassifier.pkl",
    }

    for name, filename in model_files.items():
        path = os.path.join(models_dir, filename)
        if os.path.exists(path):
            models[name] = joblib.load(path)

    # Load vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    vectorizer = joblib.load(vectorizer_path) if os.path.exists(vectorizer_path) else None

    # Load feature scaler
    scaler_path = os.path.join(models_dir, "feature_scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    return models, vectorizer, scaler


@st.cache_data
def load_metrics():
    """Load model comparison metrics."""
    metrics_path = os.path.join(project_root, "results", "metrics", "model_comparison.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None


# -------------------------------------------------------------------------
# Prediction Function
# -------------------------------------------------------------------------
def predict_email(email_text, model, vectorizer, scaler=None, is_naive_bayes=False):
    """Classify email and return prediction with confidence."""
    cleaned = preprocess_text(email_text)
    st.write("Vectorizer loaded:", vectorizer is not None)
    features = extract_features_single(
        email_text=email_text,
        sender="unknown@example.com",
        vectorizer=vectorizer,
        cleaned_text=cleaned,
        scaler=scaler
    )

    prediction = model.predict(features)[0]
    label = "Phishing" if prediction == 1 else "Legitimate"

    if hasattr(model, 'predict_proba'):
        probas = model.predict_proba(features)[0]
        confidence = float(max(probas))
        prob_legit = float(probas[0])
        prob_phish = float(probas[1])
    else:
        confidence = 1.0
        prob_legit = 0.0 if prediction == 1 else 1.0
        prob_phish = 1.0 if prediction == 1 else 0.0

    return {
        'label': label,
        'confidence': confidence,
        'prob_legitimate': prob_legit,
        'prob_phishing': prob_phish,
    }


# -------------------------------------------------------------------------
# Main Application
# -------------------------------------------------------------------------
def main():
    """Main Streamlit application."""

    # Header
    st.markdown("""
    <div class="header-container">
        <h1>🛡️ AI-Driven Phishing Email Detector</h1>
        <p>Powered by NLP & Machine Learning | IICT Summer Internship Project</p>
        <p>Indian Institute of Computing and Technology</p>
    </div>
    """, unsafe_allow_html=True)

    # Load models
    try:
        models, vectorizer, scaler = load_all_models()
        if not models or vectorizer is None:
            st.error("⚠️ Models not found! Please run `python main.py` first to train the models.")
            return
    except Exception as e:
        st.error(f"⚠️ Error loading models: {e}\nPlease run `python main.py` first.")
        return

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/security-checked--v1.png", width=80)
        st.title("Settings")

        selected_model = st.selectbox(
            "Primary Model",
            list(models.keys()),
            index=0,
            help="Select the primary model for classification"
        )

        st.markdown("---")
        st.markdown("### 📊 Model Performance")

        metrics = load_metrics()
        if metrics:
            for name, m in metrics.items():
                with st.expander(name):
                    st.metric("Accuracy", f"{m['accuracy']:.2%}")
                    st.metric("F1-Score", f"{m['f1_score']:.2%}")

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.info(
            "This tool uses NLP and Machine Learning to detect "
            "phishing emails. It analyzes text patterns, URLs, "
            "sender information, and word frequencies."
        )

    # Main content area
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("📧 Enter Email Text")
        email_input = st.text_area(
            "Paste the email content below:",
            height=300,
            placeholder="Paste the full email text here...\n\n"
                        "Example: 'Dear user, your account has been compromised. "
                        "Click here to verify your identity immediately...'"
        )

        # Example emails
        with st.expander("💡 Try Example Emails"):
            example_phishing = (
                "URGENT: Your account has been compromised! Click here immediately "
                "to verify your identity: http://secure-login.fake-bank.xyz/verify. "
                "If you don't act within 24 hours, your account will be suspended permanently. "
                "Security Team"
            )
            example_legit = (
                "Hi Team, just a reminder that our weekly standup meeting is scheduled "
                "for tomorrow at 10 AM in the main conference room. Please prepare your "
                "sprint updates. Looking forward to seeing everyone there. Best regards, Sarah"
            )

            if st.button("📩 Load Phishing Example"):
                st.session_state['email_input'] = example_phishing
                st.rerun()
            if st.button("📩 Load Legitimate Example"):
                st.session_state['email_input'] = example_legit
                st.rerun()

        # Use session state for example loading
        if 'email_input' in st.session_state:
            email_input = st.session_state.pop('email_input')
            st.text_area("Paste the email content below:", value=email_input,
                        height=300, key="loaded_input")

        analyze_clicked = st.button("🔍 Analyze Email", type="primary",
                                     use_container_width=True)

    with col2:
        st.subheader("🎯 Prediction Result")

        if analyze_clicked and email_input.strip():
            with st.spinner("Analyzing email..."):
                # Get primary model prediction
                is_nb = selected_model == "Naive Bayes"
                result = predict_email(email_input, models[selected_model],
                                       vectorizer, scaler, is_nb)

            # Display result
            if result['label'] == "Phishing":
                st.markdown(f"""
                <div class="result-phishing">
                    <div class="result-label">🚨 PHISHING DETECTED</div>
                    <div class="result-confidence">
                        Confidence: {result['confidence']:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.warning("⚠️ This email shows signs of phishing. Do NOT click any links!")
            else:
                st.markdown(f"""
                <div class="result-legitimate">
                    <div class="result-label">✅ LEGITIMATE</div>
                    <div class="result-confidence">
                        Confidence: {result['confidence']:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.success("👍 This email appears to be safe.")

            st.markdown("---")

            # Probability breakdown
            st.markdown("**Probability Breakdown:**")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.metric("Legitimate", f"{result['prob_legitimate']:.1%}")
            with prob_col2:
                st.metric("Phishing", f"{result['prob_phishing']:.1%}")

            # Progress bar
            st.progress(result['prob_phishing'],
                       text=f"Phishing Risk: {result['prob_phishing']:.1%}")

        elif analyze_clicked:
            st.warning("Please enter email text to analyze.")
        else:
            st.info("👆 Enter email text and click 'Analyze Email' to get started.")

    # All models comparison (below main content)
    if analyze_clicked and email_input.strip():
        st.markdown("---")
        st.subheader("📊 All Models Comparison")

        model_cols = st.columns(len(models))
        for idx, (name, model) in enumerate(models.items()):
            with model_cols[idx]:
                is_nb = name == "Naive Bayes"
                res = predict_email(email_input, model, vectorizer, scaler, is_nb)

                icon = "🚨" if res['label'] == "Phishing" else "✅"
                color = "#ff5252" if res['label'] == "Phishing" else "#4caf50"

                st.markdown(f"""
                <div class="model-card">
                    <h4 style="margin:0">{name}</h4>
                    <p style="font-size:1.5rem; color:{color}; margin:0.5rem 0">
                        {icon} {res['label']}
                    </p>
                    <p style="margin:0">Confidence: <b>{res['confidence']:.1%}</b></p>
                </div>
                """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class="footer">
        <p>🏛️ Indian Institute of Computing and Technology (IICT) | Summer Internship 2025</p>
        <p>AI-Driven Phishing Email Detection Using NLP</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
