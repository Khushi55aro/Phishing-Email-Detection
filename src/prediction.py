# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: prediction.py — Real-time Email Classification
# =============================================================================

"""
Prediction Module
------------------
Provides a command-line interface (CLI) for classifying emails
as phishing or legitimate in real-time.

Features:
    - Accepts email text input from the user
    - Preprocesses the input using the same NLP pipeline
    - Returns prediction label (Phishing / Legitimate)
    - Returns confidence score (probability)
    - Can use any of the 4 trained models
"""

import os
import sys
import joblib
import numpy as np

# Add src directory to path
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import preprocess_text
from feature_extraction import extract_features_single


# -------------------------------------------------------------------------
# Prediction Engine
# -------------------------------------------------------------------------
class PhishingDetector:
    """
    Phishing Email Detection engine for real-time prediction.

    Loads a trained model and vectorizer, then classifies new emails
    as either 'Phishing' or 'Legitimate' with a confidence score.

    Attributes:
        model: Trained sklearn classifier
        vectorizer: Fitted TF-IDF vectorizer
        model_name (str): Name of the loaded model
        scaler: Optional scaler for Naive Bayes model
    """

    def __init__(self, model_dir="models", model_name="logistic_regression"):
        """
        Initialize the detector by loading model and vectorizer.

        Parameters:
            model_dir (str): Directory containing saved models
            model_name (str): Name of the model file (without .pkl extension)
                Options: 'logistic_regression', 'random_forest',
                         'naive_bayes', 'mlpclassifier'
        """
        self.model_dir = model_dir
        self.model_name = model_name
        self.model = None
        self.vectorizer = None
        self.scaler = None

        self._load_model()

    def _load_model(self):
        """Load the trained model and TF-IDF vectorizer from disk."""
        # Load model
        model_path = os.path.join(self.model_dir, f"{self.model_name}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Please run main.py first to train models."
            )
        self.model = joblib.load(model_path)
        print(f"[OK] Model loaded: {self.model_name}")

        # Load vectorizer
        vectorizer_path = os.path.join(self.model_dir, "tfidf_vectorizer.pkl")
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                f"Vectorizer not found: {vectorizer_path}\n"
                "Please run main.py first to generate the vectorizer."
            )
        self.vectorizer = joblib.load(vectorizer_path)
        print(f"[OK] Vectorizer loaded")

        # Load feature scaler
        scaler_path = os.path.join(self.model_dir, "feature_scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"[OK] Feature scaler loaded")

    def predict(self, email_text, sender="unknown@example.com"):
        """
        Classify a single email as phishing or legitimate.

        Parameters:
            email_text (str): Raw email text to classify
            sender (str): Sender email address (optional)

        Returns:
            dict: Prediction results containing:
                - label (str): 'Phishing' or 'Legitimate'
                - confidence (float): Prediction confidence (0.0 - 1.0)
                - probabilities (dict): Probability for each class
        """
        # Step 1: Preprocess the email text
        cleaned_text = preprocess_text(email_text)

        # Step 2: Extract features with feature scaling applied
        features = extract_features_single(
            email_text=email_text,
            sender=sender,
            vectorizer=self.vectorizer,
            cleaned_text=cleaned_text,
            scaler=self.scaler
        )

        # Step 3: Make prediction
        prediction = self.model.predict(features)[0]

        # Step 5: Get prediction probabilities
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            confidence = max(probabilities)
            prob_dict = {
                'legitimate': round(float(probabilities[0]), 4),
                'phishing': round(float(probabilities[1]), 4),
            }
        else:
            confidence = 1.0
            prob_dict = {'legitimate': 0.0, 'phishing': 0.0}
            if prediction == 1:
                prob_dict['phishing'] = 1.0
            else:
                prob_dict['legitimate'] = 1.0

        # Map numeric prediction to label
        label = "Phishing" if prediction == 1 else "Legitimate"

        return {
            'label': label,
            'confidence': round(float(confidence), 4),
            'probabilities': prob_dict,
        }


# -------------------------------------------------------------------------
# Interactive CLI
# -------------------------------------------------------------------------
def run_interactive_cli():
    """
    Run the interactive command-line prediction system.

    Users can enter email text and receive instant predictions
    with confidence scores.
    """
    print("\n" + "=" * 60)
    print("  PHISHING EMAIL DETECTOR -- Interactive Mode")
    print("  IICT Summer Internship Project")
    print("=" * 60)

    # Initialize detector
    try:
        detector = PhishingDetector(model_dir="models",
                                    model_name="logistic_regression")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return

    print("\nType or paste an email text below and press Enter twice to classify.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        print("-" * 40)
        print("Enter email text (press Enter twice when done):")

        lines = []
        empty_line_count = 0
        while True:
            try:
                line = input()
            except EOFError:
                break

            if line.strip() == "":
                empty_line_count += 1
                if empty_line_count >= 2:
                    break
                lines.append(line)
            else:
                empty_line_count = 0
                lines.append(line)

        email_text = "\n".join(lines).strip()

        if email_text.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! Stay safe from phishing!")
            break

        if not email_text:
            print("[!] No text entered. Please try again.")
            continue

        # Get prediction
        result = detector.predict(email_text)

        # Display results
        print("\n" + "-" * 40)
        print("  PREDICTION RESULT")
        print("-" * 40)

        if result['label'] == "Phishing":
            print(f"  [ALERT] Classification: {result['label']}")
            print(f"  [!] This email appears to be PHISHING!")
        else:
            print(f"  [SAFE] Classification: {result['label']}")
            print(f"  [+] This email appears to be safe.")

        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Probabilities:")
        print(f"     Legitimate: {result['probabilities']['legitimate']:.2%}")
        print(f"     Phishing:   {result['probabilities']['phishing']:.2%}")
        print("─" * 40 + "\n")


# -------------------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------------------
if __name__ == "__main__":
    run_interactive_cli()
